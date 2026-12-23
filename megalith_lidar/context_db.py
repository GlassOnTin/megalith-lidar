"""Structured Archaeological Context Management & Scale-Preserving Int8 Vector Index.

Replaces narrative/presenter-centric archaeological commentary with reproducible,
unit-level spatial, taphonomic, chronological, and morphometric records:

1. Chronological & Typological Horizon Ontology (6 horizons + 6-bit multi-phase palimpsest
   bitmask + 20 monument subtypes) mapped cleanly over Historic England's 20,003 Scheduled
   Monuments without directional-locator bleed.
2. Spacing-Regularized, Null-Calibrated Collinear Landscape Alignment Detector (axial cone +
   2D covariance eigenvalue PCA + max-gap regularity + deterministic Monte Carlo isotropic-bearing
   scan p-value + linear road/corridor survivorship warning).
3. Taphonomic & Survivorship Bias Classifier (sub-canopy woodland protection, pasture
   upstanding survival, arable plough-levelled cropmark, degraded micro-relief, modern cuts).
4. Missing-Feature-Masked Int8 Standardized Distance k-NN Index over confirmed NHLE Scheduled
   Monuments (preserving physical scale and bank/ditch polarity without cosine saturation or
   detector-probability leakage), compactly serialized to UTF-8 JSON + base64 for static Web &
   offline Android execution.
"""

from __future__ import annotations

import base64
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

HORIZON_ORDER: List[str] = [
    "early_neolithic",
    "late_neolithic_chalcolithic",
    "early_bronze_age",
    "later_prehistoric",
    "roman_britain",
    "post_roman_to_modern",
]

HORIZON_LABELS: Dict[str, str] = {
    "early_neolithic": "Early Neolithic (c. 4000–3300 BC)",
    "late_neolithic_chalcolithic": "Late Neolithic / Chalcolithic (c. 3300–2200 BC)",
    "early_bronze_age": "Early Bronze Age (c. 2200–1500 BC)",
    "later_prehistoric": "Middle Bronze – Iron Age (c. 1500 BC–AD 43)",
    "roman_britain": "Roman Britain (AD 43–410)",
    "post_roman_to_modern": "Early Medieval – Modern (AD 410–present)",
}

SUBTYPE_ORDER: List[str] = [
    "causewayed_enclosure",
    "cursus",
    "long_barrow_chambered_tomb",
    "super_henge",
    "henge",
    "stone_timber_circle_alignment",
    "pond_barrow",
    "bell_disc_saucer_barrow",
    "barrow_cemetery",
    "bowl_round_barrow_cairn",
    "banjo_enclosure",
    "coaxial_celtic_field_system",
    "hillfort_defended_enclosure",
    "hut_circle_settlement",
    "roman_town_settlement",
    "roman_villa_temple",
    "roman_fort_camp",
    "roman_road_agger",
    "post_roman_medieval_modern",
    "unclassified_earthwork",
]

SUBTYPE_LABELS: Dict[str, str] = {
    "causewayed_enclosure": "Causewayed enclosure",
    "cursus": "Cursus / mortuary avenue",
    "long_barrow_chambered_tomb": "Long barrow / chambered tomb",
    "super_henge": "Super-henge / major ceremonial enclosure",
    "henge": "Henge / hengiform enclosure",
    "stone_timber_circle_alignment": "Stone/timber circle, row, or monolith",
    "pond_barrow": "Pond barrow (sunken basin + rim)",
    "bell_disc_saucer_barrow": "Bell / disc / saucer barrow",
    "barrow_cemetery": "Nucleated / linear barrow cemetery",
    "bowl_round_barrow_cairn": "Bowl / round barrow or cairn",
    "banjo_enclosure": "Banjo enclosure",
    "coaxial_celtic_field_system": "Coaxial / Celtic field system or dyke",
    "hillfort_defended_enclosure": "Hillfort / defended enclosure",
    "hut_circle_settlement": "Hut circle / pound settlement",
    "roman_town_settlement": "Roman town / vicus / RB settlement",
    "roman_villa_temple": "Roman villa / temple / bath house",
    "roman_fort_camp": "Roman fort / camp / signal station",
    "roman_road_agger": "Roman road agger",
    "post_roman_medieval_modern": "Medieval / industrial / modern monument",
    "unclassified_earthwork": "Scheduled earthwork / monument",
}

_DIRECTIONAL_LOCATOR_SPLIT_RE = re.compile(
    r"\b(?:"
    r"(?:\d+\s*(?:m|yds|yards)\s+)?(?:immediately\s+)?(?:north|south|east|west|"
    r"north[- ]?east|north[- ]?west|south[- ]?east|south[- ]?west|"
    r"nne|ene|ese|sse|ssw|wsw|wnw|nnw|ne|nw|se|sw)\s+of|"
    r"adjacent\s+to|near\s+to"
    r")\b",
    re.IGNORECASE,
)

_PALIMPSEST_SUBCLAUSE_RE = re.compile(
    r"\b(?:including|overlying|reusing|incorporating|superimposed\s+on|and\s+associated)\b.*",
    re.IGNORECASE,
)

_SUPER_HENGE_NAMES_RE = re.compile(
    r"\b(durrington\s+walls|marden\s+henge|avebury\s+henge|mount\s+pleasant\s+henge|waulud.s\s+bank)\b",
    re.IGNORECASE,
)

_POST_ROMAN_MODERN_RE = re.compile(
    r"\b("
    r"medieval|motte|moat|moated|abbey|priory|monastery|nunnery|friary|castle|chapel|"
    r"churchyard\s+cross|wayside\s+cross|market\s+cross|preaching\s+cross|butter\s+cross|"
    r"anglo[- ]saxon|saxon\s+burgh|viking|dovecote|fishpond|pillow\s+mound|windmill|"
    r"colliery|blast\s+furnace|limekiln|lime\s+kiln|bell\s+pit|smelt\s+mill|engine\s+house|"
    r"world\s+war|wwii|ww2|pillbox|anti[- ]aircraft|airfield|dome\s+trainer|bombing\s+decoy|"
    r"heavy\s+anti|searchlight|radar\s+station|royal\s+observer|packhorse\s+bridge|canal\s+lock"
    r")s?\b",
    re.IGNORECASE,
)

_HORIZON_BIT_PATTERNS: List[Tuple[int, re.Pattern]] = [
    (
        0,  # early_neolithic
        re.compile(
            r"\bcausewayed\s+(?:enclosure|camp)s?\b|\brobin\s+hood.s\s+ball\b|"
            r"\bcursus(?:es)?\b|\bmortuary\s+enclosures?\b|\bbank\s+barrows?\b|"
            r"\b(long\s+barrow|long\s+cairn|oval\s+barrow|chambered\s+tomb|chambered\s+barrow|"
            r"chambered\s+cairn|portal\s+dolmen|dolmen|quoit|passage\s+grave|gallery\s+grave|"
            r"cromlech|sarsen\s+chamber|entrance\s+grave|megalithic\s+tomb)s?\b",
            re.IGNORECASE,
        ),
    ),
    (
        1,  # late_neolithic_chalcolithic
        re.compile(
            r"\bearth\s+circles?\b|\b(henge|hengiform|woodhenge)s?\b|"
            r"\b(durrington\s+walls|marden\s+henge|avebury\s+henge|mount\s+pleasant\s+henge|waulud.s\s+bank)\b|"
            r"\b(stone\s+circle|timber\s+circle|standing\s+stone|menhir|stone\s+row|"
            r"stone\s+alignment|stone\s+avenue|the\s+avenue|devil.s\s+arrows|monolith|four\s+poster)s?\b",
            re.IGNORECASE,
        ),
    ),
    (
        2,  # early_bronze_age
        re.compile(
            r"\bpond\s+barrows?\b|\b(bell|disc|saucer)\s+barrows?\b|\bbarrow\s+cemeter(?:y|ies)\b|\bcairnfields?\b|"
            r"\b(bowl\s+barrow|round\s+barrow|round\s+cairn|ring\s+cairn|tor\s+cairn|"
            r"kerbed\s+cairn|platform\s+cairn|cairn\s+circle|tumulus|tumuli|cist|burial\s+mound)s?\b|"
            r"(?<!long\s)(?<!oval\s)(?<!bank\s)(?<!chambered\s)\bbarrows?\b|"
            r"(?<!long\s)(?<!chambered\s)\bcairns?\b",
            re.IGNORECASE,
        ),
    ),
    (
        3,  # later_prehistoric
        re.compile(
            r"\bbanjo\s+enclosures?\b|\bpits?\s+alignments?\b|\bpit\s+alignments?\b|"
            r"\b(hillfort|hill\s+fort|promontory\s+fort|cliff\s+castle|univallate|multivallate|"
            r"bivallate|contour\s+fort|defended\s+enclosure|defended\s+settlement|oppidum|oppida|"
            r"iron\s+age\s+enclosure)s?\b|"
            r"\b(celtic\s+field|field\s+system|coaxial\s+field|strip\s+lynchet|lynchet|reave|"
            r"cross[- ]ridge\s+dyke|linear\s+earthwork|linear\s+boundary|grim.s\s+ditch)s?\b|"
            r"\b(hut\s+circle|stone\s+hut|courtyard\s+house|\bpound\b|cornish\s+round|crannog|"
            r"prehistoric\s+settlement|bronze\s+age\s+settlement|iron\s+age\s+settlement|"
            r"prehistoric\s+enclosure)s?\b",
            re.IGNORECASE,
        ),
    ),
    (
        4,  # roman_britain
        re.compile(
            r"\b(roman\s+town|roman\s+civitas|roman\s+walled\s+town|isurium|roman\s+vicus|mansio|"
            r"romano[- ]british|romano[- ]celtic|roman\s+villa|villa\s+complex|roman\s+bath|"
            r"roman\s+temple|roman\s+shrine|roman\s+building|roman\s+fort|roman\s+fortlet|"
            r"roman\s+camp|marching\s+camp|practice\s+camp|signal\s+station|milecastle|"
            r"roman\s+amphitheatre|vallum|roman\s+road|roman\s+causeway|roman\s+street|agger)s?\b|\bvilla\b",
            re.IGNORECASE,
        ),
    ),
    (5, _POST_ROMAN_MODERN_RE),
]


def _extract_subject_horizon_mask(raw_name: str, primary_idx: int) -> int:
    mask = 1 << int(primary_idx)
    if not raw_name:
        return mask
    head_clause = _DIRECTIONAL_LOCATOR_SPLIT_RE.split(raw_name, maxsplit=1)[0].strip()
    m_pal = _PALIMPSEST_SUBCLAUSE_RE.search(raw_name)
    scan_text = f"{head_clause} {m_pal.group(0)}" if m_pal and m_pal.group(0) not in head_clause else head_clause
    for bit_idx, pat in _HORIZON_BIT_PATTERNS:
        if pat.search(scan_text):
            mask |= 1 << bit_idx
    return mask


def _match_clause_taxonomy(clause: str, area_ha: float = 0.0) -> Optional[Tuple[str, str]]:
    if not clause:
        return None
    low = clause.lower()

    if _POST_ROMAN_MODERN_RE.search(low) and not re.search(
        r"\b(barrow|henge|cursus|stone\s+circle|hillfort|hill\s+fort|iron\s+age|defended\s+settlement|"
        r"defended\s+enclosure|univallate|multivallate|promontory\s+fort|roman\s+villa|roman\s+fort|cairn)\b",
        low,
    ):
        return ("post_roman_to_modern", "post_roman_medieval_modern")

    # Archaic Historic England scheduling title for major henges ("Earth circles, cursus...")
    if re.search(r"^\s*earth\s+circles?\b", low):
        return ("late_neolithic_chalcolithic", "super_henge" if area_ha >= 2.8 else "henge")

    # Early Neolithic
    if re.search(r"\bcausewayed\s+(?:enclosure|camp)s?\b|\brobin\s+hood.s\s+ball\b", low):
        return ("early_neolithic", "causewayed_enclosure")
    if re.search(r"\bcursus(?:es)?\b|\bmortuary\s+enclosures?\b|\bbank\s+barrows?\b", low):
        return ("early_neolithic", "cursus")
    if re.search(
        r"\b(long\s+barrow|long\s+cairn|oval\s+barrow|chambered\s+tomb|chambered\s+barrow|"
        r"chambered\s+cairn|portal\s+dolmen|dolmen|quoit|passage\s+grave|gallery\s+grave|"
        r"cromlech|sarsen\s+chamber|entrance\s+grave|megalithic\s+tomb)s?\b",
        low,
    ):
        return ("early_neolithic", "long_barrow_chambered_tomb")

    # Early Bronze Age specific barrow subtypes
    if re.search(r"\bpond\s+barrows?\b", low):
        return ("early_bronze_age", "pond_barrow")
    if re.search(r"\b(bell|disc|saucer)\s+barrows?\b", low):
        return ("early_bronze_age", "bell_disc_saucer_barrow")

    # Late Neolithic / Chalcolithic henges & stone/timber settings
    if _SUPER_HENGE_NAMES_RE.search(low):
        return ("late_neolithic_chalcolithic", "super_henge")
    if re.search(r"\b(henge|hengiform|woodhenge)\b", low):
        if area_ha >= 2.8:
            return ("late_neolithic_chalcolithic", "super_henge")
        return ("late_neolithic_chalcolithic", "henge")
    if re.search(
        r"\b(stone\s+circle|timber\s+circle|standing\s+stone|menhir|stone\s+row|"
        r"stone\s+alignment|stone\s+avenue|the\s+avenue|devil.s\s+arrows|monolith|four\s+poster)s?\b",
        low,
    ):
        return ("late_neolithic_chalcolithic", "stone_timber_circle_alignment")

    # Early Bronze Age barrow cemeteries & bowl/round barrows/cairns
    if re.search(r"\bbarrow\s+cemeter(?:y|ies)\b|\bcairnfields?\b", low):
        return ("early_bronze_age", "barrow_cemetery")
    if re.search(
        r"\b(bowl\s+barrow|round\s+barrow|barrow|round\s+cairn|ring\s+cairn|tor\s+cairn|"
        r"kerbed\s+cairn|platform\s+cairn|cairn\s+circle|cairn|tumulus|tumuli|cist)s?\b",
        low,
    ):
        return ("early_bronze_age", "bowl_round_barrow_cairn")

    # Roman Britain
    if re.search(
        r"\b(roman\s+town|roman\s+civitas|roman\s+walled\s+town|isurium|roman\s+vicus|mansio|"
        r"romano[- ]british\s+settlement|romano[- ]british\s+village|romano[- ]british\s+farmstead)s?\b",
        low,
    ):
        return ("roman_britain", "roman_town_settlement")
    if re.search(
        r"\b(roman\s+villa|romano[- ]british\s+villa|villa\s+complex|roman\s+bath|"
        r"romano[- ]celtic\s+temple|roman\s+temple|roman\s+shrine|roman\s+building)s?\b|\bvilla\b",
        low,
    ):
        return ("roman_britain", "roman_villa_temple")
    if re.search(
        r"\b(roman\s+fort|roman\s+fortlet|roman\s+camp|marching\s+camp|practice\s+camp|"
        r"signal\s+station|milecastle|roman\s+amphitheatre|vallum)s?\b",
        low,
    ):
        return ("roman_britain", "roman_fort_camp")
    if re.search(r"\b(roman\s+road|roman\s+causeway|roman\s+street|agger)s?\b", low):
        return ("roman_britain", "roman_road_agger")

    # Later Prehistoric (Middle Bronze Age – Iron Age)
    if re.search(r"\bbanjo\s+enclosures?\b", low):
        return ("later_prehistoric", "banjo_enclosure")
    if re.search(
        r"\b(hillfort|hill\s+fort|promontory\s+fort|cliff\s+castle|univallate|multivallate|"
        r"bivallate|contour\s+fort|defended\s+enclosure|defended\s+settlement|oppidum|oppida|"
        r"iron\s+age\s+enclosure)s?\b",
        low,
    ):
        return ("later_prehistoric", "hillfort_defended_enclosure")
    if re.search(
        r"\b(celtic\s+field|field\s+system|coaxial\s+field|strip\s+lynchet|lynchet|reave|"
        r"cross[- ]ridge\s+dyke|linear\s+earthwork|linear\s+boundary|grim.s\s+ditch)s?\b",
        low,
    ):
        return ("later_prehistoric", "coaxial_celtic_field_system")
    if re.search(
        r"\b(hut\s+circle|stone\s+hut|courtyard\s+house|\bpound\b|cornish\s+round|crannog|"
        r"prehistoric\s+settlement|bronze\s+age\s+settlement|iron\s+age\s+settlement|"
        r"prehistoric\s+enclosure)s?\b",
        low,
    ):
        return ("later_prehistoric", "hut_circle_settlement")

    if _POST_ROMAN_MODERN_RE.search(low):
        return ("post_roman_to_modern", "post_roman_medieval_modern")
    return None


def classify_archaeological_horizon(
    name: str,
    predicted_class: str = "",
    area_ha: float = 0.0,
) -> Dict[str, Any]:
    """Classify a monument title or candidate class into primary horizon, 6-bit palimpsest mask & subtype."""
    raw = str(name or "").strip()
    if raw:
        head_clause = _DIRECTIONAL_LOCATOR_SPLIT_RE.split(raw, maxsplit=1)[0].strip()
        hit = _match_clause_taxonomy(head_clause, area_ha=area_ha)
        if hit is None:
            hit = _match_clause_taxonomy(raw, area_ha=area_ha)
        if hit is not None:
            h_code, s_code = hit
            h_idx = HORIZON_ORDER.index(h_code)
            h_mask = _extract_subject_horizon_mask(raw, h_idx)
            return {
                "horizon": h_code,
                "horizon_idx": h_idx,
                "horizon_mask": h_mask,
                "horizons_present": [HORIZON_ORDER[i] for i in range(len(HORIZON_ORDER)) if h_mask & (1 << i)],
                "horizon_label": HORIZON_LABELS[h_code],
                "subtype": s_code,
                "subtype_idx": SUBTYPE_ORDER.index(s_code),
                "subtype_label": SUBTYPE_LABELS[s_code],
            }

    cls_map = {
        "megalithic_tomb_long_barrow": ("early_neolithic", "long_barrow_chambered_tomb"),
        "stone_circle_henge_alignment": ("late_neolithic_chalcolithic", "henge"),
        "round_barrow_cairn": ("early_bronze_age", "bowl_round_barrow_cairn"),
        "hut_circle_pound_settlement": ("later_prehistoric", "hut_circle_settlement"),
        "iron_age_hillfort_banjo_enclosure": ("later_prehistoric", "hillfort_defended_enclosure"),
        "cross_ridge_dyke_field_system": ("later_prehistoric", "coaxial_celtic_field_system"),
        "roman_villa_building": ("roman_britain", "roman_villa_temple"),
        "roman_road_agger_trackway": ("roman_britain", "roman_road_agger"),
        "roman_fort_camp_settlement": ("roman_britain", "roman_fort_camp"),
    }
    h_code, s_code = cls_map.get(predicted_class, ("later_prehistoric", "unclassified_earthwork"))
    h_idx = HORIZON_ORDER.index(h_code)
    h_mask = _extract_subject_horizon_mask(raw, h_idx)
    return {
        "horizon": h_code,
        "horizon_idx": h_idx,
        "horizon_mask": h_mask,
        "horizons_present": [HORIZON_ORDER[i] for i in range(len(HORIZON_ORDER)) if h_mask & (1 << i)],
        "horizon_label": HORIZON_LABELS[h_code],
        "subtype": s_code,
        "subtype_idx": SUBTYPE_ORDER.index(s_code),
        "subtype_label": SUBTYPE_LABELS[s_code],
    }


def _scan_alignment_core(
    pts_dx_dy_az: List[Tuple[float, float, float, int]],
    min_points: int,
    cone_tol_deg: float,
    min_r2: float,
    max_gap_limit: float = 0.55,
) -> Optional[Dict[str, Any]]:
    """Fast closed-form 2x2 PCA + max-gap spacing regularity scan around focal origin (0, 0)."""
    if len(pts_dx_dy_az) + 1 < min_points:
        return None

    best: Optional[Dict[str, Any]] = None
    for seed in pts_dx_dy_az:
        ref_az = seed[2]
        corridor = [
            p
            for p in pts_dx_dy_az
            if min(abs(p[2] - ref_az), 180.0 - abs(p[2] - ref_az)) <= cone_tol_deg
        ]
        k = len(corridor) + 1
        if k < min_points:
            continue

        xs = [0.0] + [p[0] for p in corridor]
        ys = [0.0] + [p[1] for p in corridor]
        mx = sum(xs) / k
        my = sum(ys) / k
        sxx = sum((x - mx) ** 2 for x in xs) / k
        syy = sum((y - my) ** 2 for y in ys) / k
        sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(k)) / k

        tr = sxx + syy
        if tr <= 1e-6:
            continue
        disc = math.sqrt(max((sxx - syy) ** 2 + 4.0 * sxy * sxy, 0.0))
        l_max = 0.5 * (tr + disc)
        l_min = max(0.5 * (tr - disc), 0.0)
        if l_max <= 1e-6:
            continue
        r2 = l_max / (l_max + l_min)
        if r2 < min_r2:
            continue

        if abs(sxy) > 1e-9:
            vx, vy = l_max - syy, sxy
            vn = math.hypot(vx, vy)
            vx, vy = vx / vn, vy / vn
        elif sxx >= syy:
            vx, vy = 1.0, 0.0
        else:
            vx, vy = 0.0, 1.0

        proj = [(xs[i] - mx) * vx + (ys[i] - my) * vy for i in range(k)]
        proj_sorted = sorted(proj)
        span_m = proj_sorted[-1] - proj_sorted[0]
        if span_m < 140.0:
            continue

        max_gap = max(proj_sorted[i + 1] - proj_sorted[i] for i in range(k - 1))
        max_gap_ratio = max_gap / span_m
        if max_gap_ratio > max_gap_limit:
            continue

        stat = k * (r2 ** 2) * (1.0 - 0.5 * max_gap_ratio)
        if best is None or stat > best["stat"]:
            best = {
                "stat": stat,
                "count": k,
                "r2": r2,
                "vx": vx,
                "vy": vy,
                "span_m": span_m,
                "max_gap_ratio": max_gap_ratio,
                "proj": proj,
                "corridor": corridor,
            }
    return best


def _mulberry32(seed: int):
    state = seed & 0xFFFFFFFF

    def _next() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def detect_collinear_alignment(
    cand_e: float,
    cand_n: float,
    nearby_points: Iterable[Dict[str, Any]],
    max_radius_m: float = 1500.0,
    min_points: int = 4,
    cone_tol_deg: float = 9.0,
    min_r2: float = 0.88,
    max_gap_limit: float = 0.55,
    max_p_value: float = 0.05,
    n_null_trials: int = 199,
    corridor_azimuths_deg: Optional[Iterable[float]] = None,
) -> Optional[Dict[str, Any]]:
    """Detect spacing-regularized, multiple-testing-calibrated monument alignments."""
    pts: List[Dict[str, Any]] = []
    for item in nearby_points:
        e = float(item.get("easting", 0.0))
        n = float(item.get("northing", 0.0))
        dx = e - cand_e
        dy = n - cand_n
        dist = math.hypot(dx, dy)
        if 18.0 <= dist <= max_radius_m:
            if not any(math.hypot(dx - p["dx"], dy - p["dy"]) < 18.0 for p in pts):
                az_mod180 = (math.degrees(math.atan2(dx, dy)) + 360.0) % 180.0
                pts.append(
                    {
                        "dx": dx,
                        "dy": dy,
                        "dist_m": dist,
                        "az_mod180": az_mod180,
                        "name": str(item.get("name") or ""),
                        "list_entry": item.get("list_entry"),
                    }
                )

    if len(pts) + 1 < min_points:
        return None

    obs_tuples = [(p["dx"], p["dy"], p["az_mod180"], idx) for idx, p in enumerate(pts)]
    best = _scan_alignment_core(obs_tuples, min_points, cone_tol_deg, min_r2, max_gap_limit)
    if best is None:
        return None

    # Calibrate against B isotropic-bearing Monte Carlo trials preserving exact radial configuration
    radii = [p["dist_m"] for p in pts]
    rng = _mulberry32(0x517CC1B7 ^ (len(radii) * 2654435761))
    exceed = 0
    obs_stat = best["stat"] - 1e-9
    for _ in range(max(n_null_trials, 1)):
        sim_pts: List[Tuple[float, float, float, int]] = []
        for idx, r in enumerate(radii):
            th = rng() * 2.0 * math.pi
            sx = r * math.sin(th)
            sy = r * math.cos(th)
            if not any(math.hypot(sx - sp[0], sy - sp[1]) < 18.0 for sp in sim_pts):
                s_az = (math.degrees(th) + 360.0) % 180.0
                sim_pts.append((sx, sy, s_az, idx))
        sim_best = _scan_alignment_core(sim_pts, min_points, cone_tol_deg, min_r2, max_gap_limit)
        if sim_best is not None and sim_best["stat"] >= obs_stat:
            exceed += 1

    p_val = (1.0 + exceed) / (max(n_null_trials, 1) + 1.0)
    if p_val > max_p_value:
        return None

    strike_deg = (math.degrees(math.atan2(best["vx"], best["vy"])) + 360.0) % 180.0
    opp_deg = (strike_deg + 180.0) % 360.0

    corridor_warning: Optional[str] = None
    if corridor_azimuths_deg is not None:
        for raw_c in corridor_azimuths_deg:
            c_mod = (float(raw_c) + 360.0) % 180.0
            diff = min(abs(strike_deg - c_mod), 180.0 - abs(strike_deg - c_mod))
            if diff <= 10.0:
                corridor_warning = (
                    f"Parallels mapped road/boundary corridor ({c_mod:03.0f}°, Δ={diff:.1f}°) — check verge survivorship bias"
                )
                break

    proj = best["proj"]
    corridor = best["corridor"]
    ordered = sorted(range(len(proj)), key=lambda i: proj[i])
    names: List[str] = []
    for i in ordered:
        if i == 0:
            names.append("Candidate")
        else:
            orig_idx = corridor[i - 1][3]
            c_item = pts[orig_idx]
            names.append(c_item["name"] or f"NHLE #{c_item['list_entry']}")

    res: Dict[str, Any] = {
        "count": int(best["count"]),
        "r2": round(float(best["r2"]), 4),
        "p_value": round(float(p_val), 4),
        "max_gap_ratio": round(float(best["max_gap_ratio"]), 3),
        "azimuth_deg": round(strike_deg, 1),
        "reciprocal_deg": round(opp_deg, 1),
        "span_m": round(float(best["span_m"]), 0),
        "members": names[:6],
    }
    if corridor_warning:
        res["corridor_warning"] = corridor_warning
    return res


def classify_taphonomic_regime(cand: Dict[str, Any]) -> Dict[str, Any]:
    """Classify physical survival state & truncation risk from 1 m LiDAR and spatial observables."""
    rel = float(cand.get("est_local_relief_m") or 0.0)
    abs_rel = abs(rel)
    ndsm = float(cand.get("est_surface_prominence_m") or 0.0)
    has_crop = bool(cand.get("has_distinct_cropmark"))
    exg = abs(float(cand.get("cropmark_ring_exg_diff") or 0.0))
    lum = abs(float(cand.get("soilmark_core_lum_diff") or 0.0))
    has_tin = bool(cand.get("has_lidar_tin_facet"))

    env_list = list(cand.get("nearby_environmental_features") or []) + list(cand.get("osm_confounder_matches") or [])
    env_text = " ".join(
        f"{m.get('subtype', '')} {m.get('name', '')}" for m in env_list if isinstance(m, dict)
    ).lower()
    hints_text = " ".join(str(h) for h in (cand.get("environmental_confounder_hints") or [])).lower()

    truncation_alerts: List[str] = []
    if any(
        isinstance(m, dict)
        and float(m.get("distance_m", 999.0)) <= 90.0
        and any(k in str(m.get("subtype", "")).lower() for k in ("highway=", "railway="))
        for m in env_list
    ):
        truncation_alerts.append("Adjacent road/trackway cut (≤90 m)")
    if any(
        isinstance(m, dict)
        and float(m.get("distance_m", 999.0)) <= 160.0
        and any(k in str(m.get("subtype", "")).lower() for k in ("quarry", "mineshaft", "spoil_heap", "landfill"))
        for m in env_list
    ):
        truncation_alerts.append("Extractive quarry/mining margin (≤160 m)")
    if has_tin:
        truncation_alerts.append("Sparse LiDAR ground-return TIN facet")

    is_wooded = ndsm >= 2.0 or "natural=wood" in env_text or "landuse=forest" in env_text or "woodland/canopy" in hints_text
    if is_wooded:
        return {
            "regime_code": "sub_canopy_protected",
            "regime_label": "Sub-Canopy Protected Earthwork",
            "summary": f"Tree/scrub cover (nDSM {ndsm:.2f} m) shielded bare-earth relief ({rel:+.2f} m) from deep arable ploughing; check root-throw & drainage.",
            "truncation_alerts": truncation_alerts,
        }
    if abs_rel >= 0.55:
        return {
            "regime_code": "upstanding_earthwork",
            "regime_label": "Upstanding Pasture / Moorland Relief",
            "summary": f"Well-preserved surface earthwork ({rel:+.2f} m local relief, nDSM {ndsm:.2f} m) surviving in unploughed grassland, heath, or range.",
            "truncation_alerts": truncation_alerts,
        }
    if abs_rel < 0.35 and (has_crop or exg >= 0.025 or lum >= 0.025):
        return {
            "regime_code": "plough_levelled_cropmark",
            "regime_label": "Plough-Levelled Cropmark / Soilmark",
            "summary": f"Low surface relief ({rel:+.2f} m) reduced by cultivation; subsurface ditch/bank expressed via 16 m crop/soil contrast.",
            "truncation_alerts": truncation_alerts,
        }
    return {
        "regime_code": "degraded_micro_relief",
        "regime_label": "Plough-Spread / Degraded Micro-Relief",
        "summary": f"Low-amplitude earthwork ({rel:+.2f} m local relief, nDSM {ndsm:.2f} m); inspect 1 m bare-earth slope and 1888 OS map.",
        "truncation_alerts": truncation_alerts,
    }


MISSING_INT8: int = -128
QUANT_SCALE: float = 25.0

MORPH_FEATURE_NAMES: List[str] = [
    "log10_area_m2",
    "log10_enclosure_span_m",
    "ln_elongation",
    "signed_relief_m",
    "ln1p_abs_relief_m",
    "ring_barrow_score",
    "ring_inner4_m",
    "ring_rim4_m",
    "ring_ditch4_m",
    "bank_ditch_polarity_m",
    "cropmark_ring_exg_diff",
    "soilmark_core_lum_diff",
]

MORPH_FEATURE_WEIGHTS = np.array(
    [1.25, 1.35, 1.40, 1.35, 1.00, 1.15, 1.20, 1.10, 1.10, 1.25, 0.65, 0.65],
    dtype=np.float64,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def extract_morphometric_raw_vector(rec: Dict[str, Any]) -> np.ndarray:
    """Extract 12-D scale-preserving morphometric vector with NaN for unobserved features.

    Excludes detector probability (`tile_prob`) and vegetation canopy (`nDSM`) so matches reflect
    physical monument geometry, enclosed scale, and annular bank/ditch polarity alone.
    """
    area = max(float(_opt_float(rec.get("area_m2")) or 25.0), 9.0)
    elong = max(float(_opt_float(rec.get("elongation")) or 1.0), 1.0)
    rel = _clamp(float(_opt_float(rec.get("est_local_relief_m")) or 0.0), -4.0, 6.0)

    mon_ha = _opt_float(rec.get("monument_area_ha"))
    enc_span_opt = _opt_float(rec.get("enclosure_span_m"))
    if enc_span_opt is not None and enc_span_opt > 0.0:
        log_enc_span = math.log10(max(enc_span_opt, 3.0))
    elif mon_ha is not None and mon_ha > 0.0:
        enc_m2 = max(mon_ha * 10000.0, area)
        log_enc_span = math.log10(max(2.0 * math.sqrt(enc_m2 / math.pi), 3.0))
    else:
        log_enc_span = float("nan")

    ring_sc = _opt_float(rec.get("ring_barrow_score"))
    inner4 = _opt_float(rec.get("ring_inner4_m"))
    rim4 = _opt_float(rec.get("ring_rim4_m"))
    ditch4 = _opt_float(rec.get("ring_ditch4_m"))
    exg = _opt_float(rec.get("cropmark_ring_exg_diff"))
    lum = _opt_float(rec.get("soilmark_core_lum_diff"))

    polarity = (
        (_clamp(rim4, -1.0, 3.0) - _clamp(ditch4, -3.0, 1.0)) - 0.5 * _clamp(inner4, -2.5, 2.5)
        if (rim4 is not None and ditch4 is not None and inner4 is not None)
        else float("nan")
    )

    return np.array(
        [
            math.log10(area),
            log_enc_span,
            math.log(elong),
            rel,
            math.log1p(abs(rel)),
            _clamp(ring_sc, 0.0, 1.0) if ring_sc is not None else float("nan"),
            _clamp(inner4, -2.5, 2.5) if inner4 is not None else float("nan"),
            _clamp(rim4, -1.0, 3.0) if rim4 is not None else float("nan"),
            _clamp(ditch4, -3.0, 1.0) if ditch4 is not None else float("nan"),
            _clamp(polarity, -3.5, 4.5) if math.isfinite(polarity) else float("nan"),
            _clamp(exg, -0.25, 0.25) if exg is not None else float("nan"),
            _clamp(lum, -0.25, 0.25) if lum is not None else float("nan"),
        ],
        dtype=np.float64,
    )


def _form_group_from_subtype_or_class(subtype_code: str = "", predicted_class: str = "") -> str:
    if subtype_code in ("super_henge", "henge", "stone_timber_circle_alignment") or predicted_class == "stone_circle_henge_alignment":
        return "ceremonial_ring_henge"
    if subtype_code in ("long_barrow_chambered_tomb", "cursus", "causewayed_enclosure") or predicted_class == "megalithic_tomb_long_barrow":
        return "neolithic_linear_or_chambered"
    if subtype_code in ("pond_barrow", "bell_disc_saucer_barrow", "barrow_cemetery", "bowl_round_barrow_cairn") or predicted_class == "round_barrow_cairn":
        return "barrow_funerary"
    if subtype_code in ("hillfort_defended_enclosure", "banjo_enclosure") or predicted_class == "iron_age_hillfort_banjo_enclosure":
        return "defended_enclosure"
    if subtype_code.startswith("roman_") or predicted_class.startswith("roman_"):
        return "roman"
    if subtype_code == "post_roman_medieval_modern":
        return "post_roman_modern"
    return "general_earthwork"


class MorphometricKnnIndex:
    """Scale-preserving, missing-feature-masked Int8 standardized Euclidean k-NN index."""

    def __init__(
        self,
        records_meta: List[Dict[str, Any]],
        medians: np.ndarray,
        scales: np.ndarray,
        weights: np.ndarray,
        vectors_int8: np.ndarray,
        null_quantiles: np.ndarray,
    ) -> None:
        self.records_meta = records_meta
        self.medians = medians.astype(np.float64)
        self.scales = scales.astype(np.float64)
        self.weights = weights.astype(np.float64)
        self.vectors_int8 = vectors_int8.astype(np.int8)
        self.null_quantiles = null_quantiles.astype(np.float64)
        self.feature_names = list(MORPH_FEATURE_NAMES)

    @classmethod
    def from_records(cls, records: List[Dict[str, Any]]) -> "MorphometricKnnIndex":
        if not records:
            raise ValueError("Cannot build MorphometricKnnIndex from empty record list")
        raw_mat = np.vstack([extract_morphometric_raw_vector(r) for r in records])
        dim = raw_mat.shape[1]
        medians = np.zeros(dim, dtype=np.float64)
        scales = np.ones(dim, dtype=np.float64)
        v_int8 = np.full(raw_mat.shape, MISSING_INT8, dtype=np.int8)

        for j in range(dim):
            col = raw_mat[:, j]
            obs = col[np.isfinite(col)]
            if len(obs) >= 2:
                med = float(np.median(obs))
                iqr = float(np.percentile(obs, 75.0) - np.percentile(obs, 25.0))
                std = float(np.std(obs))
                sc = iqr if iqr > 1e-3 else (std if std > 1e-3 else 1.0)
            elif len(obs) == 1:
                med = float(obs[0])
                sc = 1.0
            else:
                med = 0.0
                sc = 1.0
            medians[j] = med
            scales[j] = sc

            valid_mask = np.isfinite(col)
            if np.any(valid_mask):
                z_col = np.clip((col[valid_mask] - med) / sc, -5.0, 5.0)
                v_int8[valid_mask, j] = np.clip(np.round(z_col * QUANT_SCALE), -125, 125).astype(np.int8)

        meta: List[Dict[str, Any]] = []
        for r in records:
            mon_ha = _opt_float(r.get("monument_area_ha"))
            eff_ha = mon_ha if mon_ha is not None else (float(r.get("area_m2") or 0.0) / 10000.0)
            tax = classify_archaeological_horizon(
                str(r.get("name") or ""),
                predicted_class=str(r.get("predicted_class") or ""),
                area_ha=eff_ha,
            )
            meta.append(
                {
                    "list_entry": int(r["list_entry"]),
                    "name": str(r.get("name") or ""),
                    "ngr": str(r.get("ngr") or r.get("os_grid_ref") or ""),
                    "county": str(r.get("county") or "England"),
                    "horizon_idx": int(tax["horizon_idx"]),
                    "horizon_mask": int(tax["horizon_mask"]),
                    "subtype_idx": int(tax["subtype_idx"]),
                    "area_m2": int(round(float(r.get("area_m2") or 0.0))),
                    "elongation": round(float(r.get("elongation") or 1.0), 2),
                    "relief_m": round(float(r.get("est_local_relief_m") or 0.0), 2),
                    "lat": round(float(r.get("lat") or 0.0), 5) if r.get("lat") is not None else None,
                    "lon": round(float(r.get("lon") or 0.0), 5) if r.get("lon") is not None else None,
                }
            )

        # Empirical pairwise null distribution of observed-feature standardized distance
        n_rows = v_int8.shape[0]
        rng = np.random.default_rng(20261206)
        n_pairs = min(max(n_rows * 4, 256), 8000)
        ia = rng.integers(0, n_rows, size=n_pairs)
        ib = rng.integers(0, n_rows, size=n_pairs)
        null_dists: List[float] = []
        for a, b in zip(ia, ib):
            if a == b and n_rows > 1:
                b = (a + 1) % n_rows
            va = v_int8[int(a)]
            vb = v_int8[int(b)]
            m = (va != MISSING_INT8) & (vb != MISSING_INT8)
            if not np.any(m):
                continue
            dz = (va[m].astype(np.float64) - vb[m].astype(np.float64)) / QUANT_SCALE
            w = MORPH_FEATURE_WEIGHTS[m]
            d = math.sqrt(float(np.sum(w * dz * dz) / np.sum(w)))
            null_dists.append(d)
        if not null_dists:
            null_quantiles = np.linspace(0.1, 3.0, 101)
        else:
            null_quantiles = np.percentile(np.array(null_dists, dtype=np.float64), np.linspace(0.0, 100.0, 101))

        return cls(meta, medians, scales, MORPH_FEATURE_WEIGHTS.copy(), v_int8, null_quantiles)

    def encode_query_int8(self, cand: Dict[str, Any]) -> np.ndarray:
        raw = extract_morphometric_raw_vector(cand)
        out = np.full(raw.shape, MISSING_INT8, dtype=np.int8)
        valid = np.isfinite(raw)
        if np.any(valid):
            z = np.clip((raw[valid] - self.medians[valid]) / self.scales[valid], -5.0, 5.0)
            out[valid] = np.clip(np.round(z * QUANT_SCALE), -125, 125).astype(np.int8)
        return out

    def _distance_to_null_percentile(self, d_sigma: float) -> float:
        idx = int(np.searchsorted(self.null_quantiles, d_sigma, side="right"))
        return round(min(max((idx / max(len(self.null_quantiles) - 1, 1)) * 100.0, 0.1), 99.9), 2)

    def query(
        self,
        cand: Dict[str, Any],
        top_k: int = 4,
        exclude_list_entry: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        q_i8 = self.encode_query_int8(cand)
        q_obs = q_i8 != MISSING_INT8
        n_q_obs = max(int(np.sum(q_obs)), 1)
        q_form = _form_group_from_subtype_or_class("", str(cand.get("predicted_class") or ""))

        valid_mat = (self.vectors_int8 != MISSING_INT8) & q_obs[None, :]
        shared_counts = np.sum(valid_mat, axis=1)

        dz_mat = np.where(
            valid_mat,
            (self.vectors_int8.astype(np.float64) - q_i8[None, :].astype(np.float64)) / QUANT_SCALE,
            0.0,
        )
        w_mat = np.where(valid_mat, self.weights[None, :], 0.0)
        w_sum = np.maximum(np.sum(w_mat, axis=1), 1e-8)
        d_rms = np.sqrt(np.sum(w_mat * dz_mat * dz_mat, axis=1) / w_sum)

        # Penalize missing feature coverage & incompatible architectural domains (e.g. ceremonial henge vs hillfort)
        missing_frac = np.maximum(n_q_obs - shared_counts, 0) / float(n_q_obs)
        d_eff = d_rms + 0.28 * missing_frac
        d_eff = np.where(shared_counts >= 3, d_eff, 99.0)

        if q_form != "general_earthwork":
            for i, m in enumerate(self.records_meta):
                ref_sub = SUBTYPE_ORDER[m["subtype_idx"]]
                ref_form = _form_group_from_subtype_or_class(ref_sub, "")
                if ref_form != "general_earthwork" and ref_form != q_form:
                    # Explicit architectural form mismatch penalty (e.g. ceremonial henge vs hillfort/smelt mill)
                    d_eff[i] += 0.95

        finite_d = d_eff[d_eff < 90.0]
        rms_null_q = float(np.sqrt(np.mean(finite_d * finite_d))) if len(finite_d) > 0 else 2.0
        rms_null_q = max(rms_null_q, 0.75)
        n_valid_pool = max(int(len(finite_d)), 1)

        order = np.argsort(d_eff)
        out: List[Dict[str, Any]] = []
        rank_counter = 0
        for idx in order:
            i = int(idx)
            m = self.records_meta[i]
            if exclude_list_entry is not None and m["list_entry"] == exclude_list_entry:
                continue
            rank_counter += 1
            dist_sig = float(d_eff[i])
            null_pct = round(min(max((rank_counter / float(n_valid_pool)) * 100.0, 0.05), 99.9), 2)
            affinity = max(0.0, min(1.0, 1.0 - ((dist_sig * dist_sig) / (rms_null_q * rms_null_q))))
            item = dict(m)
            item["distance_sigma"] = round(dist_sig, 3)
            item["null_percentile"] = null_pct
            item["shared_dims"] = int(shared_counts[i])
            item["similarity"] = round(affinity, 4)
            item["horizon"] = HORIZON_ORDER[m["horizon_idx"]]
            item["subtype_label"] = SUBTYPE_LABELS[SUBTYPE_ORDER[m["subtype_idx"]]]
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    def to_compact_dict(self) -> Dict[str, Any]:
        b64 = base64.b64encode(self.vectors_int8.tobytes()).decode("ascii")
        tuples = [
            [
                m["list_entry"],
                m["name"],
                m["ngr"],
                m["county"],
                m["horizon_idx"],
                m["subtype_idx"],
                m["area_m2"],
                m["elongation"],
                m["relief_m"],
                m["lat"],
                m["lon"],
            ]
            for m in self.records_meta
        ]
        return {
            "dim": int(self.vectors_int8.shape[1]),
            "count": int(self.vectors_int8.shape[0]),
            "missing_sentinel": MISSING_INT8,
            "quant_scale": QUANT_SCALE,
            "feature_names": self.feature_names,
            "medians": [round(float(x), 6) for x in self.medians],
            "scales": [round(float(x), 6) for x in self.scales],
            "weights": [round(float(x), 4) for x in self.weights],
            "null_quantiles": [round(float(x), 4) for x in self.null_quantiles],
            "vectors_int8_b64": b64,
            "parallels": tuples,
        }

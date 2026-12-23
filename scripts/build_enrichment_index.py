#!/usr/bin/env python3
"""Download, cache, and index six open UK archaeological & environmental datasets
into `docs/landscape_enrichment_index.json` for static Web & offline Android execution.

Cached raw downloads live in `data/external_sources/` (on `/mnt/bulk/megalith-lidar/`):
  1. Reimer et al. (2020) `intcal20.14c` + `p3k14c-2025.07.zip` (Zenodo 16394072, MIT/CC0)
  2. Historic England `HE_AIM_data` (OGL v3.0): WWII military confounders
  3. Historic England `HE_AIM_data` (OGL v3.0): Unscheduled Prehistoric/Roman NMP & NRHE sites
  4. Portable Antiquities Scheme (`PAS`) & British Museum Bronze Age Index (`BAI`, 0BSD/CC-BY-4.0)
     + 296 English district PAS Iron Age/Roman coin & detectorist-intensity baselines (Zenodo 24136193)
  5. Ordnance Survey `OS Open Rivers` (OGL v3.0) + `BGS 625k Superficial Deposits` (OGL v3.0)
  6. Historic England `Research_Spatial_Reports` (OGL v3.0, 13,543 investigation/geophysics reports)
"""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import math
import re
import sqlite3
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyproj
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.ops import transform as shp_transform
from shapely.strtree import STRtree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from megalith_lidar.context_db import classify_archaeological_horizon  # noqa: E402
from megalith_lidar.enrichment_db import (  # noqa: E402
    SUPERFICIAL_REGIME_LABELS,
    SUPERFICIAL_REGIMES,
    calibrate_c14_bp_intcal20,
    classify_superficial_taphonomy,
    parse_os_grid_ref_to_bng,
)

EXT_DIR = REPO_ROOT / "data" / "external_sources"
DOCS_DIR = REPO_ROOT / "docs"
UA_HEADERS = {"User-Agent": "megalith-lidar-open-research/1.0"}

WGS84_TO_BNG = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)


def _download_cached(url: str, dest: Path, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 128:
        return dest
    print(f"[download] {url} -> {dest.name} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"[download] Done {dest.name} ({dest.stat().st_size / 1048576:.2f} MB)", flush=True)
    return dest


def _arcgis_fetch_by_where(
    service_layer_url: str,
    where_clause: str,
    out_fields: str,
    cache_path: Path,
    return_centroid: bool = False,
    batch_size: int = 900,
) -> List[Dict[str, Any]]:
    if cache_path.exists() and cache_path.stat().st_size > 64:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"[arcgis] Querying IDs for {cache_path.name} ...", flush=True)
    id_params = urllib.parse.urlencode({"where": where_clause, "returnIdsOnly": "true", "f": "json"}).encode("utf-8")
    req = urllib.request.Request(f"{service_layer_url}/query", data=id_params, headers=UA_HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        id_obj = json.loads(resp.read().decode("utf-8"))
    oids = sorted(id_obj.get("objectIds") or [])
    print(f"[arcgis] {cache_path.name}: {len(oids)} matching OBJECTIDs", flush=True)
    if not oids:
        cache_path.write_text("[]", encoding="utf-8")
        return []

    batches = [oids[i : i + batch_size] for i in range(0, len(oids), batch_size)]

    def _fetch_batch(oid_chunk: List[int]) -> List[Dict[str, Any]]:
        form: Dict[str, str] = {
            "objectIds": ",".join(str(x) for x in oid_chunk),
            "outFields": out_fields,
            "outSR": "27700",
            "f": "json",
        }
        if return_centroid:
            form["returnGeometry"] = "false"
            form["returnCentroid"] = "true"
        else:
            form["returnGeometry"] = "true"
        data = urllib.parse.urlencode(form).encode("utf-8")
        for attempt in range(3):
            try:
                r = urllib.request.Request(f"{service_layer_url}/query", data=data, headers=UA_HEADERS, method="POST")
                with urllib.request.urlopen(r, timeout=90) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if "features" in payload:
                    return payload["features"]
            except Exception as exc:
                if attempt == 2:
                    raise exc
        return []

    collected: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for idx, feats in enumerate(pool.map(_fetch_batch, batches), 1):
            collected.extend(feats)
            if idx % 20 == 0 or idx == len(batches):
                print(f"[arcgis] {cache_path.name}: batch {idx}/{len(batches)} ({len(collected)} rows)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(collected, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return collected


def _spatial_dedup_points(
    rows: List[Tuple[float, float, int, Any]],
    radius_m: float,
) -> List[Any]:
    """Greedy priority-ordered spatial deduplication using cKDTree.

    `rows` items are `(easting, northing, priority_desc, payload)` sorted internally by `-priority`.
    """
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: (-r[2], r[0], r[1]))
    coords = np.array([[r[0], r[1]] for r in ordered], dtype=np.float64)
    tree = cKDTree(coords)
    suppressed = np.zeros(len(ordered), dtype=bool)
    kept: List[Any] = []
    for i in range(len(ordered)):
        if suppressed[i]:
            continue
        kept.append(ordered[i][3])
        nbrs = tree.query_ball_point(coords[i], r=radius_m)
        for j in nbrs:
            if j > i:
                suppressed[j] = True
    return kept


def stage1_radiocarbon_c14() -> List[List[Any]]:
    """Ingest IntCal20 + p3k14c-2025.07 British archaeological radiocarbon dates."""
    curve_path = _download_cached("https://intcal.org/curves/intcal20.14c", EXT_DIR / "intcal20.14c")
    zip_path = _download_cached(
        "https://zenodo.org/api/records/16394072/files/people3k/p3k14c-2025.07.zip/content",
        EXT_DIR / "p3k14c-2025.07.zip",
    )

    zf = zipfile.ZipFile(zip_path)
    csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and "p3k14c" in n.lower()]
    if not csv_names:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and zf.getinfo(n).file_size > 1_000_000]
    target_csv = sorted(csv_names, key=lambda n: -zf.getinfo(n).file_size)[0]
    print(f"[c14] Parsing {target_csv} from p3k14c-2025.07.zip ...", flush=True)

    raw_candidates: List[Dict[str, Any]] = []
    with zf.open(target_csv) as fh:
        reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
        for row in reader:
            try:
                lat_s = row.get("Lat") or row.get("lat") or ""
                lon_s = row.get("Long") or row.get("Lon") or row.get("lon") or ""
                age_s = row.get("Age") or row.get("age") or ""
                err_s = row.get("Error") or row.get("error") or ""
                if not lat_s or not lon_s or not age_s:
                    continue
                lat = float(lat_s)
                lon = float(lon_s)
                if not (49.85 <= lat <= 55.85 and -6.45 <= lon <= 1.85):
                    continue
                country = str(row.get("Country") or "").strip().lower()
                if country and any(k in country for k in ("ireland", "france", "belgium", "netherlands")):
                    continue
                bp = float(age_s)
                err = float(err_s) if err_s else 40.0
                if not (150.0 <= bp <= 11500.0 and 5.0 <= err <= 180.0):
                    continue
                raw_candidates.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "bp": bp,
                        "err": err,
                        "lab_id": str(row.get("LabID") or "").strip(),
                        "material": str(row.get("Material") or "").strip(),
                        "site_name": str(row.get("SiteName") or "").strip(),
                    }
                )
            except ValueError:
                continue

    if not raw_candidates:
        return []

    lons = np.array([r["lon"] for r in raw_candidates], dtype=np.float64)
    lats = np.array([r["lat"] for r in raw_candidates], dtype=np.float64)
    es, ns = WGS84_TO_BNG.transform(lons, lats)

    seen_labs = set()
    site_phase_buckets: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for r, e, n in zip(raw_candidates, es, ns):
        if not (60000.0 <= e <= 660000.0 and 5000.0 <= n <= 660000.0):
            continue
        lab = re.sub(r"\s+", "", r["lab_id"])[:18]
        dedup_k = (lab.lower(), int(round(r["bp"]))) if lab else (int(round(e / 50)), int(round(n / 50)), int(round(r["bp"])))
        if dedup_k in seen_labs:
            continue
        seen_labs.add(dedup_k)

        # Keep up to 1 best-precision date per (100m cell, 200-BP century bin) so single mega-excavations
        # with 120 dates don't bloat the static index while preserving full multi-phase chronology!
        bucket_k = (int(round(e / 100.0)), int(round(n / 100.0)), int(round(r["bp"] / 180.0)))
        prev = site_phase_buckets.get(bucket_k)
        if prev is None or r["err"] < prev["err"]:
            cal = calibrate_c14_bp_intcal20(r["bp"], r["err"], curve_path=curve_path)
            mat = r["material"][:26].strip()
            snm = r["site_name"][:44].strip() or "Dated archaeological context"
            site_phase_buckets[bucket_k] = {
                "e": int(round(e)),
                "n": int(round(n)),
                "bp": int(round(r["bp"])),
                "err": int(round(r["err"])),
                "cal_s": int(cal["cal_start_yr"]),
                "cal_e": int(cal["cal_end_yr"]),
                "lab": lab or "14C",
                "mat": mat,
                "site": snm,
            }

    out_rows = [
        [v["e"], v["n"], v["bp"], v["err"], v["cal_s"], v["cal_e"], v["lab"], v["mat"], v["site"]]
        for v in site_phase_buckets.values()
    ]
    out_rows.sort(key=lambda x: (x[0], x[1], x[2]))
    print(f"[c14] Indexed {len(out_rows)} calibrated British 14C site-phase dates (from {len(raw_candidates)} raw samples)", flush=True)
    return out_rows


def stage2_and_3_he_aim_and_wwii(nhle_coords: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Ingest HE_AIM_data unscheduled Prehistoric/Roman monuments + WWII military confounders (OGL v3.0)."""
    aim_url = "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/HE_AIM_data/FeatureServer/0"

    # 1. Prehistoric & Roman AIM features
    pre_where = (
        "PERIOD LIKE '%NEOLITHIC%' OR PERIOD LIKE '%BRONZE AGE%' OR PERIOD LIKE '%IRON AGE%' "
        "OR PERIOD LIKE '%PREHISTORIC%' OR PERIOD LIKE '%ROMAN%' OR PERIOD LIKE '%MESOLITHIC%'"
    )
    pre_feats = _arcgis_fetch_by_where(
        aim_url,
        pre_where,
        "OBJECTID,PERIOD,MONUMENT_TYPE,EVIDENCE_1,HE_UID,HER_NO",
        EXT_DIR / "he_aim_prehistoric_roman.json",
        return_centroid=True,
    )

    nhle_tree = cKDTree(nhle_coords)
    evidence_vocab = ["CROPMARK", "EARTHWORK", "SOILMARK", "STRUCTURE", "SUBSURFACE"]

    def _ev_idx(raw_ev: str) -> int:
        u = raw_ev.upper()
        if "EARTHWORK" in u:
            return 1
        if "CROPMARK" in u:
            return 0
        if "SOILMARK" in u:
            return 2
        if "STRUCTURE" in u or "BUILDING" in u:
            return 3
        return 4

    raw_aim_pts: List[Tuple[float, float, int, Tuple[int, int, int, str, int, str]]] = []
    for f in pre_feats:
        cen = f.get("centroid") or {}
        att = f.get("attributes") or {}
        x, y = cen.get("x"), cen.get("y")
        if x is None or y is None:
            continue
        ef, nf = float(x), float(y)
        if not (50000.0 <= ef <= 660000.0 and 5000.0 <= nf <= 660000.0):
            continue
        # Exclude features already inside NHLE Scheduled Monuments (<= 45 m from scheduled centroid)
        d_nhle, _ = nhle_tree.query([ef, nf], k=1)
        if float(d_nhle) <= 45.0:
            continue

        mtype_raw = str(att.get("MONUMENT_TYPE") or "ENCLOSURE").split("\\")[0].split("/")[0].strip()
        mtype_clean = re.sub(r"\d+$", "", mtype_raw).strip().upper()[:38] or "ENCLOSURE"
        period_raw = str(att.get("PERIOD") or "").strip()
        tax = classify_archaeological_horizon(f"{mtype_clean} {period_raw}")
        packed_h = (int(tax["horizon_mask"]) << 3) | int(tax["horizon_idx"])

        he_uid = str(att.get("HE_UID") or "").strip()
        her_no = str(att.get("HER_NO") or "").strip()
        ref = ""
        prio = 1
        if he_uid and "NONE" not in he_uid.upper() and he_uid != "0":
            ref = f"NRHE:{he_uid.split()[0][:12]}"
            prio = 3
        elif her_no and "NONE" not in her_no.upper() and her_no != "0":
            ref = f"HER:{her_no.split()[0][:12]}"
            prio = 2

        ev_i = _ev_idx(str(att.get("EVIDENCE_1") or ""))
        raw_aim_pts.append((ef, nf, prio, (int(round(ef)), int(round(nf)), packed_h, mtype_clean, ev_i, ref)))

    dedup_aim = _spatial_dedup_points(raw_aim_pts, radius_m=55.0)
    mtype_counts = Counter(t[3] for t in dedup_aim)
    mtype_vocab = [k for k, _ in mtype_counts.most_common(120)]
    mtype_to_idx = {k: i for i, k in enumerate(mtype_vocab)}
    if "OTHER MONUMENT" not in mtype_to_idx:
        mtype_to_idx["OTHER MONUMENT"] = len(mtype_vocab)
        mtype_vocab.append("OTHER MONUMENT")

    aim_rows = [
        [e_i, n_i, pk_h, mtype_to_idx.get(mt, mtype_to_idx["OTHER MONUMENT"]), ev_i, ref]
        for (e_i, n_i, pk_h, mt, ev_i, ref) in dedup_aim
    ]
    aim_rows.sort(key=lambda r: (r[0], r[1]))
    print(f"[aim] Indexed {len(aim_rows)} deduplicated unscheduled HE AIM/NRHE sites (from {len(pre_feats)} polygons)", flush=True)

    # 2. WWII & 20th-Century Military Confounders (Defence of Britain equivalents in OGL HE_AIM_data)
    wwii_where = (
        "(PERIOD LIKE '%WORLD WAR%' OR PERIOD LIKE '%20TH CENTURY%') AND "
        "(MONUMENT_TYPE LIKE '%PILLBOX%' OR MONUMENT_TYPE LIKE '%SEARCHLIGHT%' OR MONUMENT_TYPE LIKE '%ANTI AIRCRAFT%' "
        "OR MONUMENT_TYPE LIKE '%DECOY%' OR MONUMENT_TYPE LIKE '%GUN%' OR MONUMENT_TYPE LIKE '%MORTAR%' "
        "OR MONUMENT_TYPE LIKE '%RADAR%' OR MONUMENT_TYPE LIKE '%BUNKER%' OR MONUMENT_TYPE LIKE '%BATTERY%' "
        "OR MONUMENT_TYPE LIKE '%EMPLACEMENT%' OR MONUMENT_TYPE LIKE '%TRENCH%' OR MONUMENT_TYPE LIKE '%AIRFIELD%' "
        "OR MONUMENT_TYPE LIKE '%BOMB CRATER%')"
    )
    wwii_feats = _arcgis_fetch_by_where(
        aim_url,
        wwii_where,
        "OBJECTID,PERIOD,MONUMENT_TYPE,HE_UID,HER_NO",
        EXT_DIR / "he_aim_wwii_defence.json",
        return_centroid=True,
    )

    raw_wwii_pts: List[Tuple[float, float, int, Tuple[int, int, str, str]]] = []
    for f in wwii_feats:
        cen = f.get("centroid") or {}
        att = f.get("attributes") or {}
        x, y = cen.get("x"), cen.get("y")
        if x is None or y is None:
            continue
        ef, nf = float(x), float(y)
        if not (50000.0 <= ef <= 660000.0 and 5000.0 <= nf <= 660000.0):
            continue
        mt = str(att.get("MONUMENT_TYPE") or "MILITARY SITE").split("\\")[0].split("/")[0].strip()
        mt = re.sub(r"\d+$", "", mt).strip().upper()[:36] or "MILITARY SITE"
        # Prioritize circular barrow/henge-mimicking confounders (searchlights, AA batteries, decoys, gun pits, pillboxes)
        prio = 3 if any(k in mt for k in ("SEARCHLIGHT", "ANTI AIRCRAFT", "DECOY", "MORTAR", "GUN", "PILLBOX", "RADAR")) else 1
        he_uid = str(att.get("HE_UID") or "").strip()
        ref = he_uid.split()[0][:10] if (he_uid and "NONE" not in he_uid.upper() and he_uid != "0") else ""
        raw_wwii_pts.append((ef, nf, prio, (int(round(ef)), int(round(nf)), mt, ref)))

    dedup_wwii = _spatial_dedup_points(raw_wwii_pts, radius_m=65.0)
    wtype_counts = Counter(t[2] for t in dedup_wwii)
    wtype_vocab = [k for k, _ in wtype_counts.most_common(60)]
    wtype_to_idx = {k: i for i, k in enumerate(wtype_vocab)}
    if "MILITARY DEFENCE" not in wtype_to_idx:
        wtype_to_idx["MILITARY DEFENCE"] = len(wtype_vocab)
        wtype_vocab.append("MILITARY DEFENCE")

    wwii_rows = [
        [e_i, n_i, wtype_to_idx.get(wt, wtype_to_idx["MILITARY DEFENCE"]), ref]
        for (e_i, n_i, wt, ref) in dedup_wwii
    ]
    wwii_rows.sort(key=lambda r: (r[0], r[1]))
    print(f"[wwii] Indexed {len(wwii_rows)} deduplicated WWII/20C defence confounders (from {len(wwii_feats)} polygons)", flush=True)

    return (
        {"mtypes": mtype_vocab, "evidences": evidence_vocab, "rows": aim_rows},
        {"wtypes": wtype_vocab, "rows": wwii_rows},
    )


def stage4_pas_and_bai() -> Tuple[Dict[str, Any], List[List[Any]]]:
    """Ingest PAS + British Museum Bronze Age Index 1km grid + 296 English district PAS baselines."""
    pas_path = _download_cached(
        "https://raw.githubusercontent.com/MicroPasts/bronze-age-index/main/src/data/pas.csv",
        EXT_DIR / "micropasts_pas_bronze_age.csv",
    )
    bai_path = _download_cached(
        "https://raw.githubusercontent.com/MicroPasts/bronze-age-index/main/src/data/bai.csv",
        EXT_DIR / "micropasts_bm_bai.csv",
    )
    rc_zip_path = _download_cached(
        "https://zenodo.org/api/records/24136193/files/roman-coins_data_and_code.zip/content",
        EXT_DIR / "pas_roman_coins_districts.zip",
    )

    km_counts: Dict[Tuple[int, int], Dict[str, Any]] = defaultdict(lambda: {"ba": 0, "hoard": 0, "objs": Counter()})

    # 1. PAS Bronze Age CSV
    with open(pas_path, encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            bng = parse_os_grid_ref_to_bng(row.get("fourFigure") or "")
            if bng is None:
                try:
                    lat = float(row.get("fourFigureLat") or "")
                    lon = float(row.get("fourFigureLon") or "")
                    bng = WGS84_TO_BNG.transform(lon, lat)
                except ValueError:
                    continue
            e, n = bng
            if not (50000.0 <= e <= 660000.0 and 5000.0 <= n <= 660000.0):
                continue
            cell = km_counts[(int(e // 1000), int(n // 1000))]
            cell["ba"] += 1
            ot = str(row.get("objectType") or "Metalwork").strip().title()[:28]
            if "Hoard" in ot or str(row.get("TID") or "").strip():
                cell["hoard"] += 1
            cell["objs"][ot] += 1

    # 2. British Museum Bronze Age Index CSV
    with open(bai_path, encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            bng = parse_os_grid_ref_to_bng(row.get("gridRef") or "")
            if bng is None:
                try:
                    lat = float(row.get("fourFigureLat") or "")
                    lon = float(row.get("fourFigureLon") or "")
                    bng = WGS84_TO_BNG.transform(lon, lat)
                except ValueError:
                    continue
            e, n = bng
            if not (50000.0 <= e <= 660000.0 and 5000.0 <= n <= 660000.0):
                continue
            cell = km_counts[(int(e // 1000), int(n // 1000))]
            cell["ba"] += 1
            if str(row.get("hoard") or "").strip().lower() not in ("", "na", "none", "false", "0"):
                cell["hoard"] += 1
            ot = str(row.get("objectType") or "Bronze Implement").strip().title()[:28]
            cell["objs"][ot] += 1

    all_objs = Counter()
    for c in km_counts.values():
        all_objs.update(c["objs"])
    obj_vocab = [k for k, _ in all_objs.most_common(64)]
    obj_to_idx = {k: i for i, k in enumerate(obj_vocab)}
    if "Bronze Metalwork" not in obj_to_idx:
        obj_to_idx["Bronze Metalwork"] = len(obj_vocab)
        obj_vocab.append("Bronze Metalwork")

    # Sorted by km_key = km_e * 10000 + km_n for O(log N) lookup
    pas_cells: List[List[int]] = []
    for (ke, kn), info in km_counts.items():
        top_obj = info["objs"].most_common(1)[0][0] if info["objs"] else "Bronze Metalwork"
        pas_cells.append([ke * 10000 + kn, int(info["ba"]), int(info["hoard"]), obj_to_idx.get(top_obj, 0)])
    pas_cells.sort(key=lambda r: r[0])

    # 3. 296 English Districts with total PAS records, Iron Age P1 coins, Early & Late Roman coins, and PAS/km2 intensity
    zf = zipfile.ZipFile(rc_zip_path)
    districts_rows: List[List[Any]] = []
    with zf.open("roman-coins/data/districts.csv") as fh:
        for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
            try:
                # `east` and `north` in districts.csv are in units of 100 km (`cen.x / 1e5`)
                e_m = int(round(float(row["east"]) * 100000.0))
                n_m = int(round(float(row["north"]) * 100000.0))
                area_km2 = max(float(row.get("area_km2") or 1.0), 1.0)
                tot_rec = int(float(row.get("records") or 0))
                ia_p1 = int(float(row.get("P1") or 0))
                rom_coins = int(float(row.get("coins") or 0))
                pas_per_km2 = round(tot_rec / area_km2, 2)
                d_name = str(row.get("district") or "").strip()
                districts_rows.append([e_m, n_m, tot_rec, ia_p1, rom_coins, pas_per_km2, d_name])
            except (KeyError, ValueError):
                continue

    districts_rows.sort(key=lambda r: (r[0], r[1]))
    print(f"[pas] Indexed {len(pas_cells)} 1km Bronze Age PAS/BAI cells and {len(districts_rows)} PAS districts", flush=True)
    return {"obj_vocab": obj_vocab, "cells": pas_cells}, districts_rows


def _parse_gpkg_wkb_to_xy_samples(gpkg_blob: bytes, step_m: float = 180.0) -> List[Tuple[float, float]]:
    if not gpkg_blob or len(gpkg_blob) < 9 or gpkg_blob[:2] != b"GP":
        return []
    flags = gpkg_blob[3]
    env_ind = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    hdr_len = 8 + env_sizes.get(env_ind, 0)
    if len(gpkg_blob) <= hdr_len:
        return []
    try:
        geom = shapely.from_wkb(gpkg_blob[hdr_len:])
    except Exception:
        return []
    if geom is None or geom.is_empty:
        return []

    lines = [geom] if geom.geom_type == "LineString" else (list(geom.geoms) if hasattr(geom, "geoms") else [])
    pts: List[Tuple[float, float]] = []
    for ln in lines:
        coords = list(ln.coords)
        if not coords:
            continue
        pts.append((float(coords[0][0]), float(coords[0][1])))
        acc = 0.0
        for i in range(len(coords) - 1):
            x0, y0 = float(coords[i][0]), float(coords[i][1])
            x1, y1 = float(coords[i + 1][0]), float(coords[i + 1][1])
            seg = math.hypot(x1 - x0, y1 - y0)
            acc += seg
            if acc >= step_m:
                pts.append((x1, y1))
                acc = 0.0
        pts.append((float(coords[-1][0]), float(coords[-1][1])))
    return pts


def _fetch_bgs_superficial() -> List[Dict[str, Any]]:
    cache_p = EXT_DIR / "bgs_superficial_625k.json"
    if cache_p.exists() and cache_p.stat().st_size > 1024:
        return json.loads(cache_p.read_text(encoding="utf-8"))

    print("[bgs] Downloading BGS 625k Superficial Deposits polygons (OGL v3.0) ...", flush=True)
    all_feats: List[Dict[str, Any]] = []
    offset = 0
    limit = 1000
    while True:
        url = f"https://ogcapi.bgs.ac.uk/collections/bgsgeology625ksuperficial/items?limit={limit}&offset={offset}&f=json"
        req = urllib.request.Request(url, headers=UA_HEADERS)
        with urllib.request.urlopen(req, timeout=90) as resp:
            page = json.loads(resp.read().decode("utf-8"))
        feats = page.get("features") or []
        if not feats:
            break
        all_feats.extend(feats)
        offset += len(feats)
        print(f"[bgs] Fetched {len(all_feats)} BGS superficial polygons ...", flush=True)
        if len(feats) < limit:
            break

    cache_p.write_text(json.dumps(all_feats, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return all_feats


def stage5_rivers_and_superficial() -> Dict[str, Any]:
    """Ingest OS Open Rivers + BGS Superficial Deposits across all survey candidates & 4km England grid."""
    rivers_zip = _download_cached(
        "https://api.os.uk/downloads/v1/products/OpenRivers/downloads?area=GB&format=GeoPackage&redirect",
        EXT_DIR / "oprvrs_gpkg_gb.zip",
        timeout=240,
    )
    gpkg_extracted = EXT_DIR / "oprvrs_gb.gpkg"
    if not gpkg_extracted.exists() or gpkg_extracted.stat().st_size < 1_000_000:
        zf = zipfile.ZipFile(rivers_zip)
        gpkg_member = [n for n in zf.namelist() if n.lower().endswith(".gpkg")][0]
        print(f"[rivers] Extracting {gpkg_member} ...", flush=True)
        with zf.open(gpkg_member) as src, open(gpkg_extracted, "wb") as dst:
            dst.write(src.read())

    conn = sqlite3.connect(str(gpkg_extracted))
    cur = conn.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    wc_table = [t for t in tables if "watercourse_link" in t.lower()][0]
    cols = [r[1] for r in cur.execute(f"PRAGMA table_info({wc_table})").fetchall()]
    geom_col = [c for c in cols if c.lower() in ("geometry", "geom", "shape")][0]
    name_col = next((c for c in cols if c.lower() in ("watercourse_name", "name1", "distinctive_name_1", "name")), None)

    q_sql = f"SELECT {geom_col}, {name_col if name_col else 'NULL'} FROM {wc_table}"
    river_xy: List[Tuple[float, float]] = []
    river_names_per_pt: List[str] = []
    for blob, rname in cur.execute(q_sql):
        pts = _parse_gpkg_wkb_to_xy_samples(blob, step_m=180.0)
        nm_clean = str(rname or "").strip() if rname else ""
        for x, y in pts:
            if 40000.0 <= x <= 665000.0 and 0.0 <= y <= 670000.0:
                river_xy.append((x, y))
                river_names_per_pt.append(nm_clean)
    conn.close()

    print(f"[rivers] Sampled {len(river_xy)} OS Open Rivers vertices in England/borders", flush=True)
    river_arr = np.array(river_xy, dtype=np.float64)
    river_tree = cKDTree(river_arr)

    # Also build a second tree over NAMED rivers so if the closest ditch at 120 m is unnamed ("Drain"),
    # we can report e.g. "Unnamed watercourse (120 m) · River Ure (640 m)"!
    named_idx = [i for i, nm in enumerate(river_names_per_pt) if nm]
    named_tree = cKDTree(river_arr[named_idx]) if named_idx else None

    # BGS Superficial STRtree in EPSG:27700
    bgs_feats = _fetch_bgs_superficial()
    bgs_geoms: List[Any] = []
    bgs_descs: List[str] = []
    for feat in bgs_feats:
        g_json = feat.get("geometry")
        props = feat.get("properties") or {}
        if not g_json:
            continue
        try:
            g_wgs = shape(g_json)
            minx, miny, maxx, maxy = g_wgs.bounds
            if maxy < 49.8 or miny > 56.0 or maxx < -6.5 or minx > 2.0:
                continue
            g_bng = shp_transform(WGS84_TO_BNG.transform, g_wgs)
            lex_d = str(props.get("lex_d") or "").strip()
            rock_d = str(props.get("rock_d") or "").strip()
            desc = f"{lex_d} - {rock_d}".strip(" -") if rock_d else lex_d
            if desc:
                bgs_geoms.append(g_bng)
                bgs_descs.append(desc)
        except Exception:
            continue

    print(f"[bgs] Built STRtree over {len(bgs_geoms)} English BGS Superficial polygons", flush=True)
    bgs_tree = STRtree(bgs_geoms)

    # Gather all candidate points (strict 1% FPR + diagnostic + Roman + Enclosure + Thornborough + Stonehenge)
    target_sites: Dict[str, Tuple[float, float]] = {
        "SE2858579405": (428585.0, 479405.0),
        "SU1224442195": (412244.0, 142195.0),
    }
    for gj_name in ("candidates.geojson", "roman_candidates.geojson", "enclosure_candidates.geojson"):
        gj_p = DOCS_DIR / gj_name
        if not gj_p.exists():
            continue
        feats = json.loads(gj_p.read_text(encoding="utf-8")).get("features") or []
        for f in feats:
            p = (f or {}).get("properties") or {}
            if gj_name == "candidates.geojson" and not (p.get("passes_fpr_0_01") or p.get("diagnostic_png")):
                continue
            gref = re.sub(r"\s+", "", str(p.get("os_grid_ref") or "").upper())
            if gref and p.get("easting") is not None and p.get("northing") is not None:
                target_sites[gref] = (float(p["easting"]), float(p["northing"]))

    site_keys = sorted(target_sites.keys())
    query_xy = np.array([target_sites[k] for k in site_keys], dtype=np.float64)
    dists_all, idxs_all = river_tree.query(query_xy, k=1)
    if named_tree is not None:
        dists_named, idxs_named = named_tree.query(query_xy, k=1)
    else:
        dists_named, idxs_named = dists_all, idxs_all

    query_pts_shp = shapely.points(query_xy[:, 0], query_xy[:, 1])
    hit_pt_idx, hit_poly_idx = bgs_tree.query(query_pts_shp, predicate="intersects")
    pt_to_bgs_desc: Dict[int, str] = {}
    for pi, bi in zip(hit_pt_idx.tolist(), hit_poly_idx.tolist()):
        if pi not in pt_to_bgs_desc:
            pt_to_bgs_desc[pi] = bgs_descs[bi]

    rname_counter = Counter()
    lex_counter = Counter()
    raw_site_records: Dict[str, Tuple[int, int, str, int, str]] = {}
    for i, gk in enumerate(site_keys):
        qe, qn = query_xy[i]
        d_m = int(round(float(dists_all[i])))
        ri = int(idxs_all[i])
        rx, ry = river_arr[ri]
        brg_idx = int(round((((math.degrees(math.atan2(rx - qe, ry - qn)) + 360.0) % 360.0) / 22.5))) % 16

        rnm = river_names_per_pt[ri]
        if not rnm and named_tree is not None and float(dists_named[i]) <= max(d_m + 1800.0, 2200.0):
            n_orig = named_idx[int(idxs_named[i])]
            rnm = f"{river_names_per_pt[n_orig]} ({int(round(float(dists_named[i])))}m)"
        rnm = rnm or "Local watercourse"

        bgs_d = pt_to_bgs_desc.get(i, "")
        sup_cls = classify_superficial_taphonomy(bgs_d, dist_water_m=float(d_m))
        reg_idx = int(sup_cls["regime_idx"])
        short_lex = bgs_d.split(" - ")[0].title()[:36] if bgs_d else "Unmasked Bedrock"

        rname_counter[rnm] += 1
        lex_counter[short_lex] += 1
        raw_site_records[gk] = (d_m, brg_idx, rnm, reg_idx, short_lex)

    # Also build a coarse 5km England hydro/superficial fallback grid so ANY arbitrary BNG point
    # (all 20,003 NHLE sites, 5% FPR candidates, live GPS) gets superficial deposit & river distance!
    grid_xs = np.arange(82500.0, 657500.0, 5000.0)
    grid_ys = np.arange(12500.0, 657500.0, 5000.0)
    gx, gy = np.meshgrid(grid_xs, grid_ys)
    g_coords = np.column_stack([gx.ravel(), gy.ravel()])
    gd_all, gi_all = river_tree.query(g_coords, k=1)
    # Keep only land cells within <= 12 km of an OS river
    land_mask = gd_all <= 12000.0
    g_land = g_coords[land_mask]
    gd_land = gd_all[land_mask]
    gi_land = gi_all[land_mask]
    g_pts_shp = shapely.points(g_land[:, 0], g_land[:, 1])
    gh_pt, gh_poly = bgs_tree.query(g_pts_shp, predicate="intersects")
    g_to_bgs: Dict[int, str] = {}
    for pi, bi in zip(gh_pt.tolist(), gh_poly.tolist()):
        if pi not in g_to_bgs:
            g_to_bgs[pi] = bgs_descs[bi]

    rname_vocab = [k for k, _ in rname_counter.most_common()]
    rname_to_idx = {k: i for i, k in enumerate(rname_vocab)}
    lex_vocab = [k for k, _ in lex_counter.most_common()]
    lex_to_idx = {k: i for i, k in enumerate(lex_vocab)}

    def _intern(val: str, vocab: List[str], mapping: Dict[str, int]) -> int:
        if val not in mapping:
            mapping[val] = len(vocab)
            vocab.append(val)
        return mapping[val]

    site_dict = {
        gk: [d_m, b_i, _intern(rnm, rname_vocab, rname_to_idx), reg_i, _intern(lx, lex_vocab, lex_to_idx)]
        for gk, (d_m, b_i, rnm, reg_i, lx) in raw_site_records.items()
    }

    grid_5km_rows: List[List[int]] = []
    for idx_l in range(len(g_land)):
        ce5 = int(g_land[idx_l, 0] // 5000)
        cn5 = int(g_land[idx_l, 1] // 5000)
        dm = int(round(float(gd_land[idx_l])))
        b_desc = g_to_bgs.get(idx_l, "")
        sc = classify_superficial_taphonomy(b_desc, dist_water_m=float(dm))
        lx = b_desc.split(" - ")[0].title()[:36] if b_desc else "Unmasked Bedrock"
        rnm = river_names_per_pt[int(gi_land[idx_l])] or "Local watercourse"
        grid_5km_rows.append([ce5 * 1000 + cn5, dm, int(sc["regime_idx"]), _intern(lx, lex_vocab, lex_to_idx), _intern(rnm, rname_vocab, rname_to_idx)])
    grid_5km_rows.sort(key=lambda r: r[0])

    print(
        f"[hydro/bgs] Indexed exact river+superficial records for {len(site_dict)} sites + {len(grid_5km_rows)} 5km grid cells",
        flush=True,
    )
    return {
        "river_names": rname_vocab,
        "superficial_lex": lex_vocab,
        "site_hydro_superficial": site_dict,
        "hydro_5km_grid": grid_5km_rows,
    }


def stage6_investigation_reports() -> Dict[str, Any]:
    """Ingest Historic England Research Spatial Reports (geophysics, excavation, aerial & dating reports)."""
    rsr_url = "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/Historic_England_Research_Spatial_Reports/FeatureServer/475"
    feats = _arcgis_fetch_by_where(
        rsr_url,
        "1=1",
        "OBJECTID,Report_Num,Report_title,Project_type,Simple_Report_type,Keyword",
        EXT_DIR / "he_research_spatial_reports.json",
        return_centroid=False,
    )

    ptype_labels = [
        "Geophysical Survey",
        "Excavation / Evaluation",
        "Aerial & LiDAR Investigation",
        "Scientific Dating / Environmental",
        "Analytical Earthwork Survey",
        "Archaeological Assessment",
    ]

    def _classify_report_type(pt: str, st: str, kw: str, title: str) -> int:
        blob = f"{pt} {st} {kw} {title}".lower()
        if any(k in blob for k in ("geophys", "magnetom", "fluxgate", "earth resistance", "gpr", "gradiom")):
            return 0
        if any(k in blob for k in ("excavat", "trench", "evaluation", "watching brief")):
            return 1
        if any(k in blob for k in ("aerial", "lidar", "national mapping", "cropmark", "air photo")):
            return 2
        if any(k in blob for k in ("radiocarbon", "dendro", "luminesc", "aml", "environmental", "pollen", "osteol", "metallurg")):
            return 3
        if any(k in blob for k in ("analytical", "earthwork", "landscape survey", "field investigation")):
            return 4
        return 5

    seen = set()
    rows: List[List[Any]] = []
    for f in feats:
        geom = f.get("geometry") or {}
        att = f.get("attributes") or {}
        x, y = geom.get("x"), geom.get("y")
        if x is None or y is None:
            continue
        ef, nf = float(x), float(y)
        if not (50000.0 <= ef <= 660000.0 and 5000.0 <= nf <= 660000.0):
            continue
        rnum = str(att.get("Report_Num") or "").strip()
        if not rnum:
            continue
        key = (int(round(ef / 20.0)), int(round(nf / 20.0)), rnum)
        if key in seen:
            continue
        seen.add(key)

        title = re.sub(r"\s+", " ", str(att.get("Report_title") or "").strip())
        if len(title) > 68:
            title = title[:65].rsplit(" ", 1)[0] + "…"
        t_idx = _classify_report_type(
            str(att.get("Project_type") or ""),
            str(att.get("Simple_Report_type") or ""),
            str(att.get("Keyword") or ""),
            title,
        )
        rows.append([int(round(ef)), int(round(nf)), t_idx, rnum, title])

    rows.sort(key=lambda r: (r[0], r[1]))
    print(f"[reports] Indexed {len(rows)} georeferenced HE archaeological investigation/geophysics reports", flush=True)
    return {"report_types": ptype_labels, "rows": rows}


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    nhle_raw = json.loads((REPO_ROOT / "data" / "nhle_scheduled_monuments.json").read_text(encoding="utf-8"))
    nhle_coords = np.array([[float(r["easting"]), float(r["northing"])] for r in nhle_raw], dtype=np.float64)

    c14_rows = stage1_radiocarbon_c14()
    aim_pkg, wwii_pkg = stage2_and_3_he_aim_and_wwii(nhle_coords)
    pas_km_pkg, pas_districts = stage4_pas_and_bai()
    hydro_pkg = stage5_rivers_and_superficial()
    reports_pkg = stage6_investigation_reports()

    payload = {
        "schema_version": "1.0",
        "sources": {
            "c14_dates": "p3k14c 2025.07 (Bird et al., MIT/CC0) calibrated via IntCal20 (Reimer et al. 2020)",
            "aim_unscheduled": "Historic England Aerial Investigation & Mapping (HE_AIM_data, OGL v3.0) + NRHE/HER IDs",
            "wwii_defence": "Historic England NMP 20th-Century & WWII Defence Mapping (OGL v3.0)",
            "pas_material": "Portable Antiquities Scheme & British Museum National Bronze Age Index (0BSD / CC-BY-4.0)",
            "hydro_superficial": "OS Open Rivers + BGS 1:625k Superficial Deposits (OGL v3.0)",
            "investigation_reports": "Historic England Research Spatial Reports / OASIS-linked RRS (OGL v3.0)",
        },
        "superficial_regimes": SUPERFICIAL_REGIMES,
        "superficial_regime_labels": [SUPERFICIAL_REGIME_LABELS[k] for k in SUPERFICIAL_REGIMES],
        "c14_dates": c14_rows,
        "aim_mtypes": aim_pkg["mtypes"],
        "aim_evidences": aim_pkg["evidences"],
        "aim_unscheduled": aim_pkg["rows"],
        "wwii_types": wwii_pkg["wtypes"],
        "wwii_defence": wwii_pkg["rows"],
        "pas_obj_vocab": pas_km_pkg["obj_vocab"],
        "pas_km_cells": pas_km_pkg["cells"],
        "pas_districts": pas_districts,
        "river_names": hydro_pkg["river_names"],
        "superficial_lex": hydro_pkg["superficial_lex"],
        "site_hydro_superficial": hydro_pkg["site_hydro_superficial"],
        "hydro_5km_grid": hydro_pkg["hydro_5km_grid"],
        "report_types": reports_pkg["report_types"],
        "investigation_reports": reports_pkg["rows"],
    }

    out_path = DOCS_DIR / "landscape_enrichment_index.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"\nBuilt {out_path} ({size_kb:.1f} KB):\n"
        f"  c14_dates={len(c14_rows)}, aim_unscheduled={len(aim_pkg['rows'])}, wwii_defence={len(wwii_pkg['rows'])},\n"
        f"  pas_km_cells={len(pas_km_pkg['cells'])}, pas_districts={len(pas_districts)},\n"
        f"  site_hydro_superficial={len(hydro_pkg['site_hydro_superficial'])}, investigation_reports={len(reports_pkg['rows'])}"
    )


if __name__ == "__main__":
    main()

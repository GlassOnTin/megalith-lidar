#!/usr/bin/env python3
"""Ingest timestamped video/survey transcripts into docs/literature_claims.json.

Supports:
  1. Local timestamped .txt / .vtt / .json3 files (`--transcript path --source-id ID --title ...`)
  2. Direct YouTube URL ingestion via yt-dlp (`--youtube https://youtu.be/...`)

All presenter self-reference, fundraiser/subscribe prompts, and conversational filler are
stripped; surviving archaeological observations are grounded to NHLE / Megalithic Portal IDs,
EPSG:27700 coordinates, chronological horizons, epistemic status tiers, and timestamp URLs.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from megalith_lidar.transcript_claims import extract_structured_claims_from_transcript  # noqa: E402


def _parse_json3_to_lines(path: Path) -> List[str]:
    sub = json.loads(path.read_text(encoding="utf-8"))
    out: List[str] = []
    for ev in sub.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        txt = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if not txt:
            continue
        sec = int(ev.get("tStartMs", 0) // 1000)
        mm, ss = divmod(sec, 60)
        out.append(f"[{mm:02d}:{ss:02d}] {txt}")
    return out


def _parse_vtt_to_lines(path: Path) -> List[str]:
    out: List[str] = []
    cur_ts = "[00:00]"
    ts_re = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.\d+\s*-->")
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line == "WEBVTT" or line.startswith(("Kind:", "Language:")):
            continue
        m = ts_re.match(line)
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
            tot_m = hh * 60 + mm
            cur_ts = f"[{tot_m:02d}:{ss:02d}]"
            continue
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if clean and (not out or not out[-1].endswith(clean)):
            out.append(f"{cur_ts} {clean}")
    return out


def load_transcript_lines(path: Path) -> List[str]:
    if path.suffix.lower() == ".json3":
        return _parse_json3_to_lines(path)
    if path.suffix.lower() == ".vtt":
        return _parse_vtt_to_lines(path)
    return path.read_text(encoding="utf-8").splitlines()


def fetch_youtube_transcript(url: str) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="megalith_yt_") as tmp:
        tmp_dir = Path(tmp)
        pipx_pkgs = sorted(Path.home().glob(".local/share/pipx/venvs/yt-dlp/lib/python*/site-packages"))
        env = dict(**__import__("os").environ)
        if pipx_pkgs:
            env["PYTHONPATH"] = str(pipx_pkgs[-1]) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-update",
            "--ignore-errors",
            "--skip-download",
            "--write-info-json",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            "en-orig,en-GB,en",
            "--sub-format",
            "json3/vtt",
            "-o",
            str(tmp_dir / "%(id)s.%(ext)s"),
            url,
        ]
        subprocess.run(cmd, env=env, check=False)
        info_files = list(tmp_dir.glob("*.info.json"))
        if not info_files:
            raise RuntimeError(f"yt-dlp could not fetch metadata for {url}")
        info = json.loads(info_files[0].read_text(encoding="utf-8"))
        vid_id = str(info.get("id") or "unknown")
        sub_files = sorted(tmp_dir.glob(f"{vid_id}*.json3")) + sorted(tmp_dir.glob(f"{vid_id}*.vtt"))
        if not sub_files:
            raise RuntimeError(f"No English subtitles available for {url}")
        return {
            "source_id": vid_id,
            "title": str(info.get("title") or vid_id),
            "author": str(info.get("uploader") or "Unknown"),
            "base_url": f"https://youtu.be/{vid_id}",
            "lines": load_transcript_lines(sub_files[0]),
        }


def merge_claims_into_store(out_path: Path, new_claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    existing_claims: List[Dict[str, Any]] = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("claims"), list):
                existing_claims = prev["claims"]
        except Exception:
            existing_claims = []

    by_id: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for c in existing_claims + new_claims:
        cid = str(c.get("claim_id") or "")
        if not cid:
            continue
        if cid not in by_id:
            order.append(cid)
        by_id[cid] = c

    merged = [by_id[cid] for cid in order]
    merged.sort(key=lambda c: (c["citation"]["source_id"], c["citation"]["timestamp_s"]))
    payload = {
        "schema_version": "1.0",
        "description": (
            "Coordinate-grounded, non-narrative archaeological landscape claims extracted from "
            "survey transcripts and field literature, linked to NHLE Scheduled Monuments, "
            "Megalithic Portal records, epistemic confidence tiers, and timestamped citations."
        ),
        "count": len(merged),
        "claims": merged,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract structured archaeological claims into docs/literature_claims.json")
    ap.add_argument("--youtube", action="append", default=[], help="YouTube URL to fetch & ingest")
    ap.add_argument("--transcript", type=Path, help="Local .txt / .vtt / .json3 transcript file")
    ap.add_argument("--source-id", type=str, default="", help="Source ID when using --transcript")
    ap.add_argument("--title", type=str, default="", help="Source title when using --transcript")
    ap.add_argument("--author", type=str, default="", help="Source author when using --transcript")
    ap.add_argument("--base-url", type=str, default="", help="Citation base URL when using --transcript")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "literature_claims.json")
    args = ap.parse_args()

    collected: List[Dict[str, Any]] = []
    for yt_url in args.youtube:
        meta = fetch_youtube_transcript(yt_url)
        collected.extend(
            extract_structured_claims_from_transcript(
                lines=meta["lines"],
                source_id=meta["source_id"],
                title=meta["title"],
                author=meta["author"],
                base_url=meta["base_url"],
            )
        )

    if args.transcript:
        sid = args.source_id or args.transcript.stem
        burl = args.base_url or f"https://youtu.be/{sid}"
        collected.extend(
            extract_structured_claims_from_transcript(
                lines=load_transcript_lines(args.transcript),
                source_id=sid,
                title=args.title or sid,
                author=args.author or "Field Survey",
                base_url=burl,
            )
        )

    payload = merge_claims_into_store(args.out, collected)
    print(f"Ingested {len(collected)} claims -> {args.out} (total stored: {payload['count']})")


if __name__ == "__main__":
    main()

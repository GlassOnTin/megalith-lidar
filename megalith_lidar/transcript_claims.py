"""Non-narrative archaeological claim extractor & gazetteer grounder for transcripts and notes.

Transforms timestamped field/survey transcripts (e.g. yt-dlp .json3/.vtt/.txt) into
falsifiable, coordinate-grounded archaeological claims while stripping presenter ego,
first-person commentary, fundraiser/subscribe prompts, and conversational filler.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from megalith_lidar.catalog import bng_to_latlon, bng_to_os_grid_ref
from megalith_lidar.context_db import classify_archaeological_horizon

CANONICAL_GAZETTEER: List[Dict[str, Any]] = [
    {
        "patterns": [r"\bwood\s*henge\b"],
        "site_name": "Woodhenge (Class II Henge)",
        "nhle_list_entry": 1009133,
        "mp_sid": None,
        "easting": 415060.0,
        "northing": 143380.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bdurrington\s+walls\b", r"\bdrinton\s+walls\b"],
        "site_name": "Durrington Walls Super-Henge",
        "nhle_list_entry": 1009133,
        "mp_sid": None,
        "easting": 414955.0,
        "northing": 143598.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bbush\s*barrow\b"],
        "site_name": "Bush Barrow (Normanton Down Cemetery)",
        "nhle_list_entry": 1009618,
        "mp_sid": "5091",
        "easting": 411589.0,
        "northing": 141266.0,
        "horizon": "early_bronze_age",
    },
    {
        "patterns": [r"\bnormanton\s+down\s+long\s+barrow\b", r"\bnormanton\s+down\b"],
        "site_name": "Normanton Down Long Barrow & Barrow Cemetery",
        "nhle_list_entry": 1009614,
        "mp_sid": None,
        "easting": 412056.0,
        "northing": 141230.0,
        "horizon": "early_neolithic",
    },
    {
        "patterns": [r"\bking.?s?\s+barrow\s+ridge\b", r"\bnew\s+king\s+barrows\b", r"\bold\s+king\s+barrows\b"],
        "site_name": "King Barrow Ridge Linear Barrow Cemetery",
        "nhle_list_entry": 1012381,
        "mp_sid": None,
        "easting": 413453.0,
        "northing": 142241.0,
        "horizon": "early_bronze_age",
    },
    {
        "patterns": [r"\bgreater\s+cursus\b", r"\bgreat\s+cursus\b", r"\bstonehenge\s+cursus\b"],
        "site_name": "Stonehenge Greater Cursus & Eastern Terminal Long Barrow",
        "nhle_list_entry": 1009132,
        "mp_sid": None,
        "easting": 412351.0,
        "northing": 143043.0,
        "horizon": "early_neolithic",
    },
    {
        "patterns": [r"\blesser\s+cursus\b"],
        "site_name": "Stonehenge Lesser Cursus (Segmented)",
        "nhle_list_entry": 1010901,
        "mp_sid": None,
        "easting": 410511.0,
        "northing": 143486.0,
        "horizon": "early_neolithic",
    },
    {
        "patterns": [r"\brobin\s+hood.?s\s+ball\b"],
        "site_name": "Robin Hood's Ball Causewayed Enclosure",
        "nhle_list_entry": 1009593,
        "mp_sid": None,
        "easting": 410225.0,
        "northing": 145956.0,
        "horizon": "early_neolithic",
    },
    {
        "patterns": [r"\bwinterbo?urne\s+stoke\b", r"\bwinterbo?urne\s+barrows\b", r"\bwinterbo?urne\b"],
        "site_name": "Winterbourne Stoke Crossroads Barrow Group & Long Barrow",
        "nhle_list_entry": 1012368,
        "mp_sid": None,
        "easting": 410180.0,
        "northing": 141765.0,
        "horizon": "early_bronze_age",
    },
    {
        "patterns": [r"\bwilsford\s+down\b", r"\bwestfield\s+down\b", r"\blake\s+bottom\b"],
        "site_name": "Wilsford / Lake Down Barrow Cemetery & Pond Barrows",
        "nhle_list_entry": 1010874,
        "mp_sid": None,
        "easting": 411893.0,
        "northing": 139787.0,
        "horizon": "early_bronze_age",
    },
    {
        "patterns": [r"\blake\s+barrow\s+group\b", r"\blake\s+down\s+barrows\b"],
        "site_name": "Lake Barrow Group (Woodland-Protected Long & Round Barrows)",
        "nhle_list_entry": 1010875,
        "mp_sid": None,
        "easting": 411846.0,
        "northing": 139056.0,
        "horizon": "early_bronze_age",
    },
    {
        "patterns": [r"\bcone?ybury\s+henge\b"],
        "site_name": "Coneybury Henge",
        "nhle_list_entry": 1012376,
        "mp_sid": None,
        "easting": 413434.0,
        "northing": 141602.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bcone?ybury\s+barrow\b", r"\bcone?ybury\s+hill\b"],
        "site_name": "Coneybury Hill King Barrow",
        "nhle_list_entry": 1012375,
        "mp_sid": None,
        "easting": 413548.0,
        "northing": 141393.0,
        "horizon": "early_bronze_age",
    },
    {
        "patterns": [r"\bvespasian.?s\s+camp\b"],
        "site_name": "Vespasian's Camp Iron Age Hillfort",
        "nhle_list_entry": 1012126,
        "mp_sid": None,
        "easting": 414647.0,
        "northing": 141737.0,
        "horizon": "later_prehistoric",
    },
    {
        "patterns": [r"\bthe\s+avenue\b", r"\bclass\s+one\s+c\s+henge\b", r"\bstonehenge\b"],
        "site_name": "Stonehenge (Class IC Henge) & The Avenue",
        "nhle_list_entry": 1010140,
        "mp_sid": None,
        "easting": 412244.0,
        "northing": 142195.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\brudston\b"],
        "site_name": "Rudston Cursus Complex & Monolith",
        "nhle_list_entry": 1013621,
        "mp_sid": None,
        "easting": 509803.0,
        "northing": 467743.0,
        "horizon": "early_neolithic",
    },
    {
        "patterns": [r"\bdorchester\b.*\bsuper\s*henge\b", r"\bmount\s+pleasant\b"],
        "site_name": "Mount Pleasant Super-Henge (Dorchester)",
        "nhle_list_entry": 1002463,
        "mp_sid": None,
        "easting": 371095.0,
        "northing": 89935.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\blangthorpe\b"],
        "site_name": "Langthorpe Enclosure (A1(M) Truncated Ditch Circuit)",
        "nhle_list_entry": None,
        "mp_sid": "53022",
        "easting": 438520.0,
        "northing": 467510.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bsinderby\b", r"\bcinderby\b"],
        "site_name": "Sinderby Henge (Unscheduled Community LiDAR Discovery)",
        "nhle_list_entry": None,
        "mp_sid": "54008",
        "easting": 434280.0,
        "northing": 481000.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bcana\s+barn\b"],
        "site_name": "Cana Barn Henge (Ure–Swale Alignment)",
        "nhle_list_entry": 1009790,
        "mp_sid": None,
        "easting": 436056.0,
        "northing": 471846.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bhutton\s+moor\b"],
        "site_name": "Hutton Moor Henge (Ure–Swale Alignment)",
        "nhle_list_entry": 1009789,
        "mp_sid": None,
        "easting": 435250.0,
        "northing": 473533.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bdevil.?s\s+arrows\b"],
        "site_name": "Devil's Arrows Standing Stone Alignment (Boroughbridge)",
        "nhle_list_entry": 1014705,
        "mp_sid": None,
        "easting": 439152.0,
        "northing": 466430.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\baldborough\b"],
        "site_name": "Aldborough Roman Town (Isurium Brigantum)",
        "nhle_list_entry": 1003133,
        "mp_sid": None,
        "easting": 440662.0,
        "northing": 466600.0,
        "horizon": "roman_britain",
    },
    {
        "patterns": [r"\bold\s+burrow(?:\s+roman\s+fortlet)?\b"],
        "site_name": "Old Burrow Roman Fortlet (Exmoor)",
        "nhle_list_entry": 1020809,
        "mp_sid": None,
        "easting": 278798.0,
        "northing": 149344.0,
        "horizon": "roman_britain",
    },
    {
        "patterns": [r"\blong\s+meg\b"],
        "site_name": "Long Meg and Her Daughters Stone Circle & Enclosure",
        "nhle_list_entry": 1007866,
        "mp_sid": None,
        "easting": 356847.0,
        "northing": 537164.0,
        "horizon": "late_neolithic_chalcolithic",
    },
    {
        "patterns": [r"\bthornborough(?!\s+archaeology\s+group)\b"],
        "site_name": "Thornborough Henges (Northern, Central & Southern Alignment)",
        "nhle_list_entry": 1004912,
        "mp_sid": "1292629588",
        "easting": 428585.0,
        "northing": 479405.0,
        "horizon": "late_neolithic_chalcolithic",
    },
]

_EGO_OR_FILLER_RE = re.compile(
    r"\b("
    r"please\s+like\s+the\s+video|subscribe|catch\s+you\s+on\s+the\s+next|"
    r"throw\s+(?:them\s+)?some\s+money|give\s+them\s+some\s+money|donate\s+to\s+the\s+fundraiser|"
    r"raise\s+\d+\s+pounds|raised\s+the\s+\d+\s+pounds|hoping\s+to\s+raise\s+some\s+more|"
    r"click\s+on\s+that\s+fundraiser|angry\s+at\s+you|planning\s+a\s+wedding|having\s+my\s+wedding|"
    r"because\s+i.?m\s+right|eat\s+my\s+own\s+legs|don.?t\s+judge\s+me|"
    r"not\s+impressed\s+by\s+it\s+personally|waffling\s+about\s+aerial|thank\s+you\s+(?:all\s+)?so\s+much\s+for\s+watching"
    r")\b",
    re.IGNORECASE,
)

_ARCHAEOLOGICAL_PREDICATE_RE = re.compile(
    r"\b("
    r"henges?|class\s+(?:one|two|1|2|i|ii)[abce]?|causewayed|cursus(?:es)?|long\s+barrows?|pond\s+barrows?|"
    r"bell\s+barrows?|disc\s+barrows?|round\s+barrows?|flanking\s+ditch(?:es)?|outer\s+ditch(?:es)?|berms?|"
    r"celtic\s+fields?|field\s+systems?|banjo\s+enclosures?|hill\s*forts?|palaeo\s*channels?|paleo\s*channels?|"
    r"survivorship\s+bias|plough(?:ed|ing)?|plow(?:ed|ing)?|woodlands?|planted\s+trees|quarr(?:y|ies)|motorways?|a1m|cut\s+by|cuts\s+through|"
    r"oppida|oppidum|brigantes|roman\s+towns?|roman\s+fortlets?|signal\s+stations?|standing\s+stones|plaques?|lozenges?|crop\s*marks?|150\s*m|18\s+to\s+20\s*m"
    r")\b",
    re.IGNORECASE,
)

_TRAIT_DETECTORS: List[Tuple[str, str, re.Pattern]] = [
    ("class_ii_henge", "Class II henge (two opposed causewayed entrances)", re.compile(r"\bclass\s+(?:two|2|ii)\s+henge\b|\btwo\s+causewayed\s+entrances\b", re.I)),
    ("class_ic_henge", "Class IC henge (single entrance, external ditch)", re.compile(r"\bclass\s+(?:one|1|i)\s*c\s+henge\b|\bditch\s+on\s+the\s+outside\s+of\s+the\s+bank\b", re.I)),
    ("thornborough_2a_outer_ditch", "Outer concentric ditch + internal berm (Thornborough / Class IIA form)", re.compile(r"\bouter\s+ditch\b|\btype\s+2a\b|\bclass\s+2a\b|\bberm\b", re.I)),
    ("super_henge", "Super-henge scale enclosure", re.compile(r"\bsuper\s*henge\b", re.I)),
    ("causewayed_enclosure_early_neo", "Early Neolithic segmented causewayed enclosure (~4000 BC)", re.compile(r"\bcausewayed\s+enclosure\b", re.I)),
    ("cursus_monument", "Early Neolithic elongated cursus earthwork", re.compile(r"\b(?:greater|lesser)?\s*cursus\b", re.I)),
    ("flanking_ditch_long_barrow", "Earthen long barrow with flanking quarry ditches", re.compile(r"\bflanking\s+ditch(?:es)?\b|\blong\s+barrow\b", re.I)),
    ("pond_barrows", "Pond barrow cluster (sunken basin + annular rim)", re.compile(r"\bpond\s+barrows?\b", re.I)),
    ("enclosed_barrow_group", "Outer bank-and-ditch enclosing round barrow group", re.compile(r"\benclosure\s+with\s+an\s+outer\s+ditch.*\bbarrows\s+inside\b", re.I)),
    ("collinear_barrow_alignment", "Linear barrow alignment along shared trajectory/ridge", re.compile(r"\bline\s+in\s+the\s+landscape\b|\bsame\s+trajectory\b|\bbarrow\s+ridge\b", re.I)),
    ("avenue_palaeochannel_crossing", "Processional avenue dog-leg crossing palaeochannel to river", re.compile(r"\bpaleo\s*channel\b|\bpalaeo\s*channel\b|\bmega\s+dog\s+leg\b", re.I)),
    ("celtic_field_systems", "Adjacent Bronze/Iron Age–Roman coaxial ('Celtic') field system", re.compile(r"\bceltic\s+field\s+systems?\b", re.I)),
    ("iron_age_hillfort", "Iron Age univallate/defended hillfort", re.compile(r"\bhill\s*fort\b", re.I)),
    ("oppidum_hypothesis", "Competing Iron Age Brigantian oppidum vs Neolithic enclosure hypothesis", re.compile(r"\boppidum\b|\bbrigantes\b", re.I)),
    ("woodland_taphonomic_protection", "Woodland / plantation cover prevented arable plough levelling", re.compile(r"\bplanted\s+trees\b|\bprivate\s+woodland\b|\bnobody.?s\s+been\s+able\s+to\s+pl(?:ow|ough)\b", re.I)),
    ("range_survivorship_bias", "Military range / unploughed pasture survivorship bias", re.compile(r"\bsurvivorship\s+bias\b|\bmilitary\s+firing\s+range\b", re.I)),
    ("plough_denudation_cropmark", "Arable plough-denudation; surviving via cropmark / low LiDAR relief", re.compile(r"\bplo(?:w|ugh)ed\s+away\b|\bresult\s+of\s+plo(?:w|ugh)ing\b|\bcircular\s+stain\b|\bcrop\s*marks?\b", re.I)),
    ("modern_road_or_quarry_truncation", "Truncated by modern road/motorway cut or aggregate quarry", re.compile(r"\bcut\s+by\s+the\s+modern\s+road\b|\ba1m\s+motorway\s+that\s+cuts\b|\btarmac\s+quarry\b|\bdestroyed\s+the\s+tail\s+end\b", re.I)),
    ("ditch_150m_by_20m_scale", "Measured ~150 m ditch segment, 18–20 m wide", re.compile(r"\b150\s*m\s+long\b|\b18\s+to\s+20\s*m\s+wide\b", re.I)),
    ("excavated_chalk_plaques", "Excavated incised Late Neolithic chalk plaques", re.compile(r"\bchalk\b.*\bplaques\b", re.I)),
    ("excavated_gold_lozenges", "Antiquarian Early Bronze Age gold lozenge grave assemblage", re.compile(r"\bgolden?\s+lozenges?\b", re.I)),
    ("unexcavated_undated", "Unexcavated / lacks radiometric dating", re.compile(r"\bnever\s+been\s+dated\b|\byet\s+to\s+be\s+dated\b|\bnever\s+been\s+excavated\b", re.I)),
]

_ASR_NORMALIZATION_SUBS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bdrinton\s+walls\b", re.IGNORECASE), "Durrington Walls"),
    (re.compile(r"\bcinderby\b", re.IGNORECASE), "Sinderby"),
    (re.compile(r"\bwood\s+henge\b", re.IGNORECASE), "Woodhenge"),
    (re.compile(r"\bbushbarrow\b", re.IGNORECASE), "Bush Barrow"),
    (re.compile(r"\bwinterborne\b", re.IGNORECASE), "Winterbourne"),
    (re.compile(r"\bconey?bury\b", re.IGNORECASE), "Coneybury"),
    (re.compile(r"\bthe\s+space\b", re.IGNORECASE), ""),
    (re.compile(r"\s*\[(snorts|laughter|music|applause)\]\s*", re.IGNORECASE), " "),
]

_YORKSHIRE_CONTEXT_RE = re.compile(
    r"\b(thornborough|langthorpe|devil.?s\s+arrows|boroughbridge|sinderby|cinderby|cana\s+barn|hutton\s+moor|yorkshire|a1m)\b",
    re.IGNORECASE,
)
_EXMOOR_CONTEXT_RE = re.compile(
    r"\b(exmoor|devon|somerset|lynmouth|martinshoe|bristol\s+channel|fortlet|signal\s+station)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_CLUTTER_SENTENCE_RE = re.compile(
    r"(?:"
    r"\bdon.?t\s+ask\s+me\b|\bi\s+have\s+no\s+idea\b|\bi\s+will\s+argue\s+till\s+my\s+deathbed\b|"
    r"\bwhy\s+did\s+i\s+pay\b|\bwhistle[- ]stop\s+tour\b|\bon\s+our\s+little\s+tour\b|"
    r"\bvideo\s+upcoming\b|\bmake\s+a\s+video\b|\brecorded\s+an\s+interview\b|"
    r"\bpark\s+multiple\s+cars\b|\bbig\s+hoo-ha\b|\bwe\s+all\s+know\s+and\s+love\b|"
    r"\bmost\s+famous\s+(?:sort\s+of\s+)?(?:of\s+the\s+)?henge|\bgo\s+on\s+wikipedia\b|\bphoto\s+for\s+henges\b|"
    r"\bstarting\s+off,\s+this\s+right\s+here\b|\bi\s+was\s+lucky\s+enough\b"
    r")",
    re.IGNORECASE,
)


def is_ego_or_filler_utterance(text: str) -> bool:
    """Return True if an utterance is presenter self-promotion, fundraiser, or ego filler."""
    return bool(_EGO_OR_FILLER_RE.search(str(text or "")))


def normalize_transcript_text(text: str, regional_context: str = "") -> str:
    out = str(text or "")
    ctx = f"{out} {regional_context}"
    # Region-scoped ASR homonym guard: never rewrite Exmoor's Old Burrow Roman Fortlet (#1020809) to Yorkshire's Aldborough (#1003133)
    if not _EXMOOR_CONTEXT_RE.search(ctx):
        if re.search(r"\bold\s+burrow\s+roman\s+town\b", out, re.IGNORECASE):
            out = re.sub(r"\bold\s+burrow\s+roman\s+town\b", "Aldborough Roman Town (Isurium Brigantum)", out, flags=re.IGNORECASE)
        elif _YORKSHIRE_CONTEXT_RE.search(ctx) and re.search(r"\bold\s+burrow\b", out, re.IGNORECASE):
            out = re.sub(r"\bold\s+burrow\b", "Aldborough", out, flags=re.IGNORECASE)
    for pat, repl in _ASR_NORMALIZATION_SUBS:
        out = pat.sub(repl, out)
    # Collapse repeated ASR stutters ("the Vespasian's camp the Vespasian's camp")
    out = re.sub(r"\b([A-Za-z']+(?:\s+[A-Za-z']+){0,2})\s+\1\b", r"\1", out, flags=re.IGNORECASE)
    out = re.sub(r"\b([A-Za-z']+(?:\s+[A-Za-z']+){0,2})\s+\1\b", r"\1", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(uh|um|hey\s+ho|boom,?|like,\s+|you\s+know,?\s*)\b", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip(" ,;-")
    return out


def _extract_modality_and_quote(norm_text: str) -> Tuple[str, str]:
    low = norm_text.lower()
    if re.search(r"\b(never\s+been\s+dated|yet\s+to\s+be\s+dated|never\s+been\s+excavated|no\s+proper\s+dating)\b", low):
        modality = "undated_unexcavated"
    elif re.search(r"\b(could\s+be\s+argued|competing|disputed|some\s+suggestions|others\s+argue)\b", low):
        modality = "contested"
    elif re.search(r"\b(might\b|possibly|perhaps|may\s+be|hypothesis|suggested)\b", low):
        modality = "hypothesized"
    elif re.search(r"\b(probably|likely|assumed|appears\s+to\s+be)\b", low):
        modality = "probable"
    else:
        modality = "confirmed"

    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm_text) if s.strip()]
    best_quote = ""
    for sent in raw_sents:
        if is_ego_or_filler_utterance(sent) or _FIRST_PERSON_CLUTTER_SENTENCE_RE.search(sent):
            continue
        if _ARCHAEOLOGICAL_PREDICATE_RE.search(sent):
            c = _clean_objective_clause(sent)
            if len(c) >= 20:
                best_quote = c
                break
    if not best_quote and raw_sents:
        best_quote = _clean_objective_clause(raw_sents[0])
    if len(best_quote) > 160:
        best_quote = best_quote[:157].rsplit(" ", 1)[0] + "…"
    return modality, best_quote


def _parse_timestamped_lines(lines: Iterable[str]) -> List[Tuple[int, str]]:
    parsed: List[Tuple[int, str]] = []
    ts_re = re.compile(r"^\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]\s*(.*)$")
    for raw in lines:
        s = str(raw or "").strip()
        if not s:
            continue
        m = ts_re.match(s)
        if m:
            if m.group(3) is not None:
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            else:
                sec = int(m.group(1)) * 60 + int(m.group(2))
            parsed.append((sec, m.group(4).strip()))
        else:
            parsed.append((parsed[-1][0] if parsed else 0, s))
    return parsed


def _resolve_gazetteer_matches_in_order(text: str) -> List[Dict[str, Any]]:
    """Return matched gazetteer sites ordered by their FIRST appearance offset in `text`."""
    found: List[Tuple[int, int, Dict[str, Any]]] = []
    for entry in CANONICAL_GAZETTEER:
        best_pos: Optional[int] = None
        best_len = 0
        for pat in entry["patterns"]:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                pos = m.start()
                mlen = m.end() - m.start()
                if best_pos is None or pos < best_pos or (pos == best_pos and mlen > best_len):
                    best_pos = pos
                    best_len = mlen
        if best_pos is not None:
            found.append((best_pos, -best_len, entry))

    found.sort(key=lambda t: (t[0], t[1]))
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for _, _, entry in found:
        if entry["site_name"] not in seen:
            seen.add(entry["site_name"])
            deduped.append(entry)
    return deduped


def _extract_traits(text: str) -> List[Tuple[str, str]]:
    hits: List[Tuple[str, str]] = []
    for code, desc, pat in _TRAIT_DETECTORS:
        if pat.search(text):
            hits.append((code, desc))
    return hits


def _classify_claim_category_and_epistemic_status(
    text: str,
    primary_site: Dict[str, Any],
    trait_codes: List[str],
) -> Tuple[str, str]:
    low = text.lower()
    if "oppidum_hypothesis" in trait_codes or "unexcavated_undated" in trait_codes or any(
        w in low for w in ("might", "maybe", "possibly", "nobody knows", "hypothesis", "suggested", "i might be wrong")
    ):
        epistemic = "unverified_hypothesis"
    elif any(c in trait_codes for c in ("excavated_chalk_plaques", "excavated_gold_lozenges")) or any(
        w in low for w in ("excavat", "dug it")
    ):
        epistemic = "excavated_assemblage"
    elif primary_site.get("nhle_list_entry") is not None and any(
        w in low for w in ("class ", "cursus", "causewayed", "pond barrow", "long barrow", "hill fort", "hillfort")
    ):
        epistemic = "scheduled_record"
    else:
        epistemic = "lidar_observable"

    if any(
        c in trait_codes
        for c in (
            "woodland_taphonomic_protection",
            "range_survivorship_bias",
            "plough_denudation_cropmark",
            "modern_road_or_quarry_truncation",
        )
    ):
        category = "taphonomy_truncation"
    elif any(c in trait_codes for c in ("excavated_chalk_plaques", "excavated_gold_lozenges")):
        category = "excavation_assemblage"
    elif any(c in trait_codes for c in ("collinear_barrow_alignment", "avenue_palaeochannel_crossing")) or any(
        w in low for w in ("parallel", "enclosure around", "chain with", "view over", "looking over")
    ):
        category = "spatial_alignment"
    elif primary_site.get("nhle_list_entry") is None:
        category = "unscheduled_discovery"
    else:
        category = "typology_morphology"

    return category, epistemic


def _clean_objective_clause(sentence: str) -> str:
    s = sentence.strip()
    # Strip leading conversational framing ("going by memory, that's called X.", "Anyway, ranting aside,")
    s = re.sub(
        r"^(?:anyway,?\s*(?:ranting\s+aside,?)?\s*|going\s+by\s+memory,?\s*|so,?\s*|but\s+look,?\s*|"
        r"this\s+(?:weird\s+thing\s+)?right\s+here\s+is\s+|that.?s\s+that\s+site\s+there,?\s*which\s+is\s+)",
        "",
        s,
        flags=re.IGNORECASE,
    )
    # Strip trailing self-reference ("if you want to be correct", "I think", "to my knowledge")
    s = re.sub(
        r",?\s*(?:if\s+you\s+want\s+to\s+be\s+correct|i\s+think|i\s+want\s+to\s+say|as\s+you\s+can\s+see)\b",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s+", " ", s).strip(" ,;-")
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def _synthesize_structured_assertion(
    norm_text: str,
    primary_site: Dict[str, Any],
    related_names: List[str],
    traits: List[Tuple[str, str]],
) -> str:
    """Synthesize a concise, third-person archaeological context record without presenter ego."""
    trait_descs = [desc for _, desc in traits]
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", norm_text) if s.strip()]
    clean_sentences: List[str] = []
    for sent in raw_sentences:
        if is_ego_or_filler_utterance(sent) or _FIRST_PERSON_CLUTTER_SENTENCE_RE.search(sent):
            continue
        if re.search(r"\b(i|me|my)\b", sent, flags=re.IGNORECASE) and trait_descs:
            # Prefer extracted third-person trait descriptors over first-person narration
            continue
        if _ARCHAEOLOGICAL_PREDICATE_RE.search(sent):
            c = _clean_objective_clause(sent)
            if len(c) >= 18:
                clean_sentences.append(c)

    parts: List[str] = []
    if trait_descs:
        parts.append("; ".join(trait_descs[:4]) + ".")
    elif clean_sentences:
        first_c = clean_sentences[0]
        parts.append(first_c if first_c.endswith((".", "!", "?")) else first_c + ".")
    if related_names:
        parts.append(f"Spatial/typological relation: {', '.join(related_names[:3])}.")

    out = " ".join(parts).strip()
    if len(out) > 310:
        out = out[:307].rsplit(" ", 1)[0] + "..."
    return out


def extract_structured_claims_from_transcript(
    lines: Iterable[str],
    source_id: str,
    title: str,
    author: str,
    base_url: str,
    window_sec: int = 32,
) -> List[Dict[str, Any]]:
    """Extract coordinate-grounded, non-narrative archaeological claims from timestamped transcript lines."""
    parsed = _parse_timestamped_lines(lines)
    if not parsed:
        return []

    full_doc_context = f"{title} " + " ".join(txt for _, txt in parsed[:40])
    windows: List[Tuple[int, str]] = []
    cur_start: Optional[int] = None
    cur_parts: List[str] = []
    for sec, txt in parsed:
        if is_ego_or_filler_utterance(txt) and not _ARCHAEOLOGICAL_PREDICATE_RE.search(txt):
            continue
        if cur_start is None:
            cur_start = sec
            cur_parts = [txt]
            continue

        joined_cur = " ".join(cur_parts)
        cur_gaz = _resolve_gazetteer_matches_in_order(normalize_transcript_text(joined_cur, full_doc_context))
        nxt_gaz = _resolve_gazetteer_matches_in_order(normalize_transcript_text(txt, full_doc_context))
        switches_primary_site = bool(
            cur_gaz
            and nxt_gaz
            and nxt_gaz[0]["site_name"] not in {g["site_name"] for g in cur_gaz}
            and joined_cur.rstrip().endswith((".", "!", "?"))
            and not re.search(r"\b(similar|compared|bigger\s+than|smaller\s+than|chain\s+with|parallel\s+to)\b", txt, re.I)
        )

        if not switches_primary_site and sec - cur_start <= window_sec and len(joined_cur) < 480:
            cur_parts.append(txt)
        else:
            windows.append((cur_start, joined_cur))
            cur_start = sec
            cur_parts = [txt]
    if cur_start is not None and cur_parts:
        windows.append((cur_start, " ".join(cur_parts)))

    claims: List[Dict[str, Any]] = []
    seen_site_cat: set = set()
    active_context_site: Optional[Dict[str, Any]] = None

    for start_sec, raw_text in windows:
        norm_text = normalize_transcript_text(raw_text, full_doc_context)
        if not _ARCHAEOLOGICAL_PREDICATE_RE.search(norm_text):
            continue

        gaz_hits = _resolve_gazetteer_matches_in_order(norm_text) or _resolve_gazetteer_matches_in_order(raw_text)
        if not gaz_hits:
            if active_context_site is not None:
                gaz_hits = [active_context_site]
            else:
                continue

        # Carry forward active subject when a window opens with anaphoric "it / this section / that cuts through"
        opens_anaphorically = bool(
            active_context_site is not None
            and re.match(r"^(?:that\s+is\s+the\s+a1m|this\s+top\s+section|there\s+have\s+been\s+some\s+suggestions)", norm_text, re.I)
            and active_context_site["site_name"] != gaz_hits[0]["site_name"]
        )
        if opens_anaphorically and active_context_site is not None:
            primary = active_context_site
            related = [g["site_name"] for g in gaz_hits if g["site_name"] != primary["site_name"]]
        else:
            primary = gaz_hits[0]
            active_context_site = primary
            related = [g["site_name"] for g in gaz_hits[1:]]

        traits = _extract_traits(norm_text)
        trait_codes = [c for c, _ in traits]
        category, epistemic = _classify_claim_category_and_epistemic_status(norm_text, primary, trait_codes)

        dedup_sig = (primary["site_name"], category)
        if dedup_sig in seen_site_cat:
            continue

        assertion = _synthesize_structured_assertion(norm_text, primary, related, traits)
        if len(assertion) < 20 or is_ego_or_filler_utterance(assertion):
            continue
        modality, evidence_quote = _extract_modality_and_quote(norm_text)

        seen_site_cat.add(dedup_sig)
        easting = float(primary["easting"])
        northing = float(primary["northing"])
        lat, lon = bng_to_latlon(easting, northing)
        ngr = bng_to_os_grid_ref(easting, northing, digits=10)
        tax = classify_archaeological_horizon(primary["site_name"])
        mm, ss = divmod(int(start_sec), 60)
        ts_hms = f"{mm:02d}:{ss:02d}"
        sep = "&" if "?" in base_url else "?"
        cite_url = f"{base_url}{sep}t={int(start_sec)}s"
        claim_id = hashlib.sha1(f"{source_id}:{start_sec}:{primary['site_name']}:{category}".encode("utf-8")).hexdigest()[:12]

        claims.append(
            {
                "claim_id": claim_id,
                "site_name": primary["site_name"],
                "nhle_list_entry": primary["nhle_list_entry"],
                "mp_sid": primary["mp_sid"],
                "os_grid_ref": ngr,
                "easting": round(easting, 1),
                "northing": round(northing, 1),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "horizon": primary.get("horizon") or tax["horizon"],
                "claim_category": category,
                "epistemic_status": epistemic,
                "modality": modality,
                "observed_traits": trait_codes,
                "structured_assertion": assertion,
                "evidence_quote": evidence_quote,
                "related_sites": related,
                "citation": {
                    "source_type": "video_transcript",
                    "source_id": source_id,
                    "title": title,
                    "author": author,
                    "timestamp_s": int(start_sec),
                    "timestamp_hms": ts_hms,
                    "url": cite_url,
                },
            }
        )

    return claims
